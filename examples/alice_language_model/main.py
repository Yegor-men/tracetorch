"""Train an online byte model with stateful temporal mixing and residual FFNs.

Run: python examples/alice_language_model/main.py --device cuda
"""

import argparse
import hashlib
from copy import deepcopy
import math
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

import tracetorch as tt

EXAMPLE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = EXAMPLE_ROOT.parent / "data"
CORPUS_URL = "https://www.gutenberg.org/ebooks/11.txt.utf-8"


def load_corpus(corpus_path, max_bytes):
    if corpus_path is None:
        corpus_path = DATA_ROOT / "alice.txt"
        if not corpus_path.exists():
            corpus_path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(CORPUS_URL, timeout=60) as response:
                content = response.read()
            corpus_path.write_bytes(content)
        content = corpus_path.read_bytes()
        # Keep Gutenberg's source file intact; train on the book, not its licence header/footer.
        start_marker = b"*** START OF THE PROJECT GUTENBERG EBOOK"
        end_marker = b"*** END OF THE PROJECT GUTENBERG EBOOK"
        start = content.find(start_marker)
        end = content.find(end_marker)
        if start >= 0:
            content = content[content.find(b"\n", start) + 1:end if end >= 0 else None]
    else:
        # Read only the requested budget when using a larger local corpus.
        with corpus_path.open("rb") as source:
            content = source.read(max_bytes if max_bytes else -1)
    if max_bytes:
        content = content[:max_bytes]
    return torch.tensor(list(content), dtype=torch.long)


def make_streams(tokens, batch_size):
    """Split contiguous text into fixed lanes, returning [T, B] byte indices."""
    steps = tokens.numel() // batch_size
    if steps < 2:
        raise ValueError("Corpus split must contain at least two bytes per stream lane")
    return tokens[:steps * batch_size].view(batch_size, steps).T.contiguous()


class FeedbackLIF(tt.Module):
    """Filter projected events in a separate, narrower memory space."""

    def __init__(self, width, memory, firing):
        super().__init__()
        self.lif = tt.snn.LIF(width, beta=torch.rand(width), threshold=0.5, spike_fn=firing)
        self.write = nn.Linear(width, memory, bias=False)
        self.trace = tt.snn.EMA(memory, beta=0.9)
        self.read = nn.Linear(memory, width, bias=False)

    def forward(self, x):
        self.lif.ensure_states(x, features=self.lif.num_features)
        # Project the previous event inside this step's graph. A write after
        # the prediction would lose its only gradient path at detach_states().
        history = self.trace(self.write(self.lif.event))
        return self.lif(x + self.read(history))


def make_neuron(width, kind, spike):
    firing = getattr(tt.snn.spike_fn, spike)
    if kind == "feedback":
        return FeedbackLIF(width, max(1, width // 2), firing)
    if kind == "lif":
        return tt.snn.LIF(width, beta=torch.rand(width), threshold=0.5, spike_fn=firing)
    if kind == "filtered":
        return nn.Sequential(
            tt.snn.EMA(width, beta=torch.rand(width)),
            tt.snn.LIF(width, beta=torch.rand(width), threshold=0.5, spike_fn=firing),
        )
    raise ValueError(f"Unknown neuron: {kind}")


def feed_forward(width, dropout):
    return nn.Sequential(nn.Linear(width, 4*width), nn.SiLU(), nn.Dropout(dropout),
                         nn.Linear(4*width, width), nn.Dropout(dropout))


class TemporalBlock(nn.Module):
    def __init__(self, width, dropout=0.1, neuron="feedback", spike="smooth"):
        super().__init__()
        self.lin1 = nn.Linear(width, width)
        self.neuron = make_neuron(width, neuron, spike)
        self.lin2 = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.temporal_norm = nn.LayerNorm(width)
        self.ffn = feed_forward(width, dropout)
        self.ffn_norm = nn.LayerNorm(width)

    def forward(self, x):
        mixed = self.lin2(self.neuron(self.lin1(x)))
        x = self.temporal_norm(x + self.dropout(mixed))
        return self.ffn_norm(x + self.ffn(x))


class ByteSNN(tt.Module):
    def __init__(self, width=128, depth=3, dropout=0.1, neuron="feedback", spike="smooth"):
        super().__init__()
        self.embedding = nn.Embedding(256, width)
        self.embedding_norm = nn.LayerNorm(width)
        self.blocks = nn.Sequential(*(TemporalBlock(width, dropout, neuron, spike) for _ in range(depth)))
        self.readout = nn.Linear(width, 256)

    def forward(self, byte):
        return self.readout(self.blocks(self.embedding_norm(self.embedding(byte))))


def make_optimizer(model, learning_rate):
    # Decaying raw sigmoid/softplus parameters would impose an arbitrary preferred dynamic.
    matrix = [p for p in model.parameters() if p.ndim >= 2]
    vector = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": matrix, "weight_decay": 0.01},
                              {"params": vector, "weight_decay": 0}], lr=learning_rate)


def make_ema_model(model, decay):
    """Average parameters after updates while keeping sequence states independent."""
    def average(averaged, current, updates):
        return averaged.lerp(current, 1 - decay)

    return torch.optim.swa_utils.AveragedModel(model, avg_fn=average)


def run_epoch(model, streams, optimizer=None, description="Training", ema_model=None):
    training = optimizer is not None
    model.train(training)
    model.reset_states()
    totals = torch.zeros(3, device=streams.device)
    count = 0
    steps = range(len(streams)-1)
    progress = tqdm(steps, desc=description, unit="step") if training else steps
    with torch.set_grad_enabled(training):
        for timestep in progress:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(streams[timestep])
            targets = streams[timestep+1]
            loss = F.cross_entropy(logits, targets)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if ema_model is not None:
                    ema_model.update_parameters(model)
                model.detach_states()
            log_probabilities = logits.detach().log_softmax(-1)
            entropy = -(log_probabilities.exp() * log_probabilities).sum() / math.log(2)
            totals += torch.stack([loss.detach()*targets.numel(),
                                   (logits.argmax(-1) == targets).sum(), entropy])
            count += targets.numel()
            if training and (timestep % 25 == 0 or timestep == len(streams)-2):
                average_loss, accuracy, mean_entropy = (totals/count).tolist()
                progress.set_postfix(loss=f"{average_loss:.3f}", BPB=f"{average_loss/math.log(2):.3f}",
                                     acc=f"{accuracy:.1%}", H=f"{mean_entropy:.2f}b", refresh=False)
    model.reset_states()
    loss, accuracy, entropy = (totals/count).tolist()
    return {"loss": loss, "bpb": loss/math.log(2), "accuracy": accuracy, "entropy": entropy}


def generate(model, prompt, length, device, temperature=0.8, seed=123):
    model.eval()
    model.reset_states()
    result = bytearray(prompt.encode("utf-8"))
    if not result or temperature <= 0:
        raise ValueError("Prompt must be nonempty and temperature positive")
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for byte in result:
            logits = model(torch.tensor([byte], device=device))
        for _ in range(length):
            next_byte = torch.multinomial((logits/temperature).softmax(-1), 1,
                                          generator=generator).squeeze(-1)
            result.append(next_byte.item())
            logits = model(next_byte)
    model.reset_states()
    return result.decode("utf-8", errors="replace")


def check_continuation(model, checkpoint, device):
    model.eval()
    model.reset_states()
    sequence = torch.tensor(list(b"Alice was beginning to get very tired."), device=device).unsqueeze(1)
    cursor = 16
    with torch.no_grad():
        for byte in sequence[:cursor]:
            model(byte)
        torch.save({"states": model.save_states(), "sequence": sequence.cpu(), "cursor": cursor},
                   checkpoint.parent / "states.pt")
        expected = torch.stack([model(byte) for byte in sequence[cursor:]])
        saved_model = torch.load(checkpoint, map_location=device, weights_only=True)
        saved = torch.load(checkpoint.parent / "states.pt", map_location=device, weights_only=True)
        restored = ByteSNN(**saved_model["config"]).to(device).eval()
        restored.load_state_dict(saved_model["weights"])
        restored.load_states(saved["states"])
        actual = torch.stack([restored(byte) for byte in saved["sequence"][saved["cursor"]:]])
    torch.testing.assert_close(actual, expected)
    model.reset_states()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--max-bytes", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--neuron", choices=("lif", "filtered", "feedback"), default="feedback")
    parser.add_argument("--spike", choices=("smooth", "deterministic"), default="smooth")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--prompt", default="Alice ")
    parser.add_argument("--generate-bytes", type=int, default=180)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=EXAMPLE_ROOT / "checkpoints" / "model.pt")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.depth, args.threads) < 1:
        parser.error("counts must be positive")
    if min(args.max_bytes, args.generate_bytes) < 0 or not 0 <= args.dropout < 1 or args.learning_rate <= 0:
        parser.error("byte limits must be nonnegative, dropout in [0,1), and learning rate positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokens = load_corpus(args.corpus, args.max_bytes)
    corpus_hash = hashlib.sha256(bytes(tokens.tolist())).hexdigest()
    first, second = int(0.8*len(tokens)), int(0.9*len(tokens))
    train = make_streams(tokens[:first], args.batch_size).to(args.device)
    validation = make_streams(tokens[first:second], args.batch_size).to(args.device)
    test = make_streams(tokens[second:], args.batch_size).to(args.device)
    config = {key: getattr(args, key) for key in ("width", "depth", "dropout", "neuron", "spike")}
    model = ByteSNN(**config).to(args.device)
    ema_model = make_ema_model(model, args.ema_decay)
    optimizer = make_optimizer(model, args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs,
                                                          eta_min=args.learning_rate/20)
    run = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
           if key not in ("checkpoint", "data_root", "corpus", "device", "threads")}
    run.update(torch=str(torch.__version__), tracetorch=tt.__version__)
    run["corpus_sha256"] = corpus_hash
    history, best_loss = [], float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        training = run_epoch(model, train, optimizer, f"Epoch {epoch}/{args.epochs}",
                             ema_model=ema_model)
        held_out = run_epoch(model, validation)
        ema_validation = run_epoch(ema_model.module, validation)
        candidate, selected_loss, weight_source = model, held_out["loss"], "online"
        if ema_validation["loss"] < selected_loss:
            candidate, selected_loss, weight_source = ema_model.module, ema_validation["loss"], "ema"
        scheduler.step()
        history.append({"train": training, "validation": held_out, "ema_validation": ema_validation})
        print(f"Validation: BPB={held_out['bpb']:.4f}, next-byte accuracy={held_out['accuracy']:.2%}, H={held_out['entropy']:.3f} bits")
        print(f"EMA validation: BPB={ema_validation['bpb']:.4f}, next-byte accuracy={ema_validation['accuracy']:.2%}, H={ema_validation['entropy']:.3f} bits")
        print(generate(candidate, args.prompt, args.generate_bytes, args.device))
        if selected_loss < best_loss:
            best_loss = selected_loss
            torch.save({"run": run, "weights": deepcopy(candidate.state_dict()),
                        "training_weights": deepcopy(model.state_dict()),
                        "optimizer": optimizer.state_dict(), "weight_source": weight_source, "ema_decay": args.ema_decay,
                        "epoch": epoch, "config": config, "history": history}, args.checkpoint)
    best = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(best["weights"])
    final = run_epoch(model, test)
    print(f"Selected {best['weight_source']} weights from epoch {best['epoch']}: "
          f"test BPB={final['bpb']:.4f}, next-byte accuracy={final['accuracy']:.2%}")
    check_continuation(model, args.checkpoint, args.device)
    print(f"Weights: {args.checkpoint}; stream memory: {args.checkpoint.parent / 'states.pt'}")


if __name__ == "__main__":
    main()
