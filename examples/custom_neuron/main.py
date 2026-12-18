"""Recognize spoken digits with matrix-shaped synaptic histories.

Run: python examples/custom_neuron/main.py --device cuda
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import h5py
import tonic

import tracetorch as tt

EXAMPLE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = EXAMPLE_ROOT.parent / "data"


def normalize_mixture(logits):
    return logits.softmax(-1)


class MultiTraceLIF(tt.Module):
    """Mix independently shaped synaptic histories before delayed membrane reset."""

    def __init__(self, width, trace_decays=(0.2, 0.5, 0.8, 0.98)):
        super().__init__()
        self.width = width
        self.define_state("syn", (width, len(trace_decays)))
        self.define_state("mem", (width,))
        self.define_state("prev_output", (width,))
        decays = torch.tensor(trace_decays).expand(width, -1).clone()
        self.define_parameter("alpha", decays, transform=tt.transforms.unit_interval)
        self.define_parameter("mixture", torch.full_like(decays, 1/len(trace_decays)),
                              learnable=len(trace_decays) > 1,
                              transform=tt.transforms.Transform(normalize_mixture, torch.log))
        self.define_parameter("beta", 0.8 + 0.199 * torch.rand(width),
                              transform=tt.transforms.unit_interval)
        self.define_parameter("threshold", torch.full((width,), 0.5),
                              transform=tt.transforms.positive)

    def forward(self, x):
        self.ensure_states(x, features=self.width)
        self.syn = self.alpha * self.syn + (1-self.alpha) * x.unsqueeze(-1)
        current = (self.mixture * self.syn).sum(-1)
        self.mem = self.beta * (self.mem - self.threshold * self.prev_output) + current
        self.prev_output = tt.snn.spike_fn.smooth(self.mem - self.threshold)
        return self.prev_output.clone()


class RecurrentBlock(tt.Module):
    def __init__(self, width, histories):
        super().__init__()
        self.input = nn.Linear(width, width)
        self.feedback = nn.Linear(width, width, bias=False)
        nn.init.orthogonal_(self.feedback.weight, gain=0.1)
        self.neuron = MultiTraceLIF(width, (0.5,) if histories == 1 else (0.2, 0.5, 0.8, 0.98))
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        self.neuron.ensure_states(x, features=self.neuron.width)
        firing = self.neuron(self.input(x) + self.feedback(self.neuron.prev_output))
        return self.norm(x + self.output(firing))


class AudioModel(tt.Module):
    def __init__(self, width=128, histories=4):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(140, width), nn.LayerNorm(width))
        self.blocks = nn.Sequential(RecurrentBlock(width, histories), nn.Dropout(0.2),
                                    RecurrentBlock(width, histories), nn.Dropout(0.2))
        self.accumulator = tt.snn.LI(width, beta=0.9 + 0.099 * torch.rand(width))
        self.readout = nn.Linear(width, 20)

    def forward(self, events):
        bands = F.avg_pool1d(events.unsqueeze(1), 5).squeeze(1)
        features = self.blocks(self.input(torch.log1p(bands)))
        return self.readout(self.accumulator(features))


def collate_recordings(batch):
    # Expand compact integer counts only for the batch being processed.
    events, labels = zip(*batch)
    return torch.stack(events).float(), torch.tensor(labels)


def get_dataloaders(data_root, batch_size, train_samples=0, test_samples=0, steps=50, seed=0,
                    validation_speaker=0):
    source = tonic.datasets.SHD(data_root, train=True)
    test_source = tonic.datasets.SHD(data_root, train=False)
    indices = torch.randperm(len(source), generator=torch.Generator().manual_seed(seed)).tolist()
    # Most test recordings come from unseen speakers. Hold out a complete training speaker
    # so checkpoint selection also measures generalization across voices.
    speakers = source.speaker
    validation_indices = [index for index in indices if speakers[index] == validation_speaker]
    train_indices = [index for index in indices if speakers[index] != validation_speaker]
    if not validation_indices or not train_indices:
        raise ValueError("validation_speaker must identify one of the official training speakers")
    if train_samples:
        train_indices = train_indices[:train_samples]
    test_indices = list(range(len(test_source)))
    if test_samples:
        test_indices = test_indices[:test_samples]

    def frame(dataset, selected):
        # Bin seconds directly. Scaling the stored float16 times to microseconds
        # before widening them can overflow and erase the temporal information.
        framed = []
        with h5py.File(Path(dataset.location_on_system) / dataset.data_filename, "r") as data:
            times, units, labels = data["spikes/times"], data["spikes/units"], data["labels"]
            for index in selected:
                t = torch.as_tensor(times[index], dtype=torch.float64)
                channels = torch.as_tensor(units[index], dtype=torch.long)
                duration = t[-1] - t[0]
                if not torch.isfinite(t).all() or duration <= 0:
                    raise ValueError(f"Invalid spike times at recording {index}")
                bins = ((t - t[0]) * steps / duration).long().clamp_max(steps - 1)
                counts = torch.bincount(700 * bins + channels, minlength=steps * 700)
                dtype = torch.uint8 if counts.max() <= 255 else torch.int32
                framed.append((counts.view(steps, 700).to(dtype), int(labels[index])))
        return framed

    train = frame(source, train_indices)
    validation = frame(source, validation_indices)
    test = frame(test_source, test_indices)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate_recordings,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(validation, batch_size=batch_size, collate_fn=collate_recordings),
        DataLoader(test, batch_size=batch_size, collate_fn=collate_recordings),
    )


def shift_channels(events):
    """Shift training frequencies and scale counts to vary channel position and overall activity."""
    shifts = torch.randint(-50, 51, (events.shape[0], 1, 1), device=events.device)
    channels = torch.arange(700, device=events.device).view(1, 1, 700) - shifts
    shifted = torch.gather(events, 2, channels.clamp(0, 699).expand_as(events))
    gain = events.new_empty(events.shape[0], 1, 1).uniform_(0.5, 1.5)
    return shifted * ((channels >= 0) & (channels < 700)) * gain


def forward_sequence(model, events, shuffle_time=False):
    model.reset_states()
    sequence = events.transpose(0, 1)
    if shuffle_time:
        sequence = sequence[torch.randperm(len(sequence), device=events.device)]
    for frame in sequence:
        scores = model(frame)
    return scores / len(sequence)


def make_ema_model(model, decay):
    """Average parameters after updates while keeping sequence states independent."""
    def average(averaged, current, updates):
        return averaged.lerp(current, 1 - decay)

    return torch.optim.swa_utils.AveragedModel(model, avg_fn=average)


def run_epoch(model, dataloader, device, optimizer=None, description="Training", ema_model=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = entropy_sum = count = 0
    batches = tqdm(dataloader, desc=description, unit="batch") if training else dataloader
    with torch.set_grad_enabled(training):
        for events, labels in batches:
            events, labels = events.to(device), labels.to(device)
            if training:
                events = shift_channels(events)
                optimizer.zero_grad(set_to_none=True)
            logits = forward_sequence(model, events)
            loss = F.cross_entropy(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if ema_model is not None:
                    ema_model.update_parameters(model)
            probabilities = logits.detach().softmax(-1)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(-1) == labels).sum().item()
            entropy_sum += -(probabilities * probabilities.clamp_min(1e-12).log2()).sum().item()
            count += len(labels)
            if training:
                batches.set_postfix(loss=f"{loss_sum/count:.3f}", acc=f"{correct/count:.1%}",
                                    H=f"{entropy_sum/count:.2f}b", refresh=False)
    model.reset_states()
    return {"loss": loss_sum/count, "accuracy": correct/count, "entropy": entropy_sum/count}


def show_predictions(model, events, labels, device):
    model.eval()
    with torch.no_grad():
        probabilities = forward_sequence(model, events.to(device)).softmax(-1).cpu()
    model.reset_states()
    for label, row in zip(labels, probabilities):
        values, indices = row.topk(3)
        guesses = ", ".join(f"{index.item()}: {value.item():.0%}" for index, value in zip(indices, values))
        print(f"Validation recording: label={label.item()}; top three [{guesses}]")
    return probabilities


def check_continuation(model, events, checkpoint, device):
    model.eval()
    model.reset_states()
    sequence = events.transpose(0, 1)
    cursor = len(sequence)//2
    with torch.no_grad():
        for frame in sequence[:cursor]:
            model(frame)
        torch.save({"states": model.save_states(), "events": events.cpu(), "cursor": cursor},
                   checkpoint.parent / "states.pt")
        expected = torch.stack([model(frame) for frame in sequence[cursor:]])
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        saved = torch.load(checkpoint.parent / "states.pt", map_location=device, weights_only=True)
        restored = AudioModel(weights["width"], weights["run"]["histories"]).to(device).eval()
        restored.load_state_dict(weights["weights"])
        restored.load_states(saved["states"])
        actual = torch.stack([restored(frame) for frame in saved["events"].transpose(0, 1)[saved["cursor"]:]])
    torch.testing.assert_close(actual, expected)
    model.reset_states()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--histories", type=int, choices=(1, 4), default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--validation-speaker", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=0)
    parser.add_argument("--test-samples", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=EXAMPLE_ROOT / "checkpoints" / "model.pt")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.steps, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("counts and learning rate must be positive")
    if min(args.train_samples, args.test_samples) < 0:
        parser.error("sample limits must be nonnegative")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    train, validation, test = get_dataloaders(args.data_root, args.batch_size, args.train_samples,
        args.test_samples, args.steps, args.seed, args.validation_speaker)
    model = AudioModel(args.width, args.histories).to(args.device)
    ema_model = make_ema_model(model, args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.learning_rate/20)
    preview_events, preview_labels = next(iter(validation))
    preview_events, preview_labels = preview_events[:3], preview_labels[:3]
    run = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
           if key not in ("checkpoint", "data_root", "corpus", "device", "threads")}
    run.update(torch=str(torch.__version__), tracetorch=tt.__version__)
    history, best_loss = [], float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train, args.device, optimizer, f"Epoch {epoch}/{args.epochs}",
                             ema_model=ema_model)
        model.eval()
        model.compile_parameters()
        try:
            held_out = run_epoch(model, validation, args.device)
        finally:
            model.decompile_parameters()
        ema_validation = run_epoch(ema_model.module, validation, args.device)
        candidate, selected_loss, weight_source = model, held_out["loss"], "online"
        if ema_validation["loss"] < selected_loss:
            candidate, selected_loss, weight_source = ema_model.module, ema_validation["loss"], "ema"
        scheduler.step()
        history.append({"train": training, "validation": held_out, "ema_validation": ema_validation})
        print(f"Validation: loss={held_out['loss']:.4f}, accuracy={held_out['accuracy']:.2%}, H={held_out['entropy']:.3f} bits")
        print(f"EMA validation: loss={ema_validation['loss']:.4f}, accuracy={ema_validation['accuracy']:.2%}, H={ema_validation['entropy']:.3f} bits")
        show_predictions(candidate, preview_events, preview_labels, args.device)
        if selected_loss < best_loss:
            best_loss = selected_loss
            torch.save({"run": run, "weights": deepcopy(candidate.state_dict()),
                        "training_weights": deepcopy(model.state_dict()),
                        "optimizer": optimizer.state_dict(), "weight_source": weight_source, "ema_decay": args.ema_decay,
                        "epoch": epoch, "width": args.width, "steps": args.steps,
                        "history": history}, args.checkpoint)
    best = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(best["weights"])
    final = run_epoch(model, test, args.device)
    print(f"Selected {best['weight_source']} weights from epoch {best['epoch']}: "
          f"test accuracy={final['accuracy']:.2%}, loss={final['loss']:.4f}")
    check_continuation(model, preview_events[:2].to(args.device), args.checkpoint, args.device)
    print(f"Weights: {args.checkpoint}")


if __name__ == "__main__":
    main()
