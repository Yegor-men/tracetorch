"""Recognize digits by retaining 784 separately revealed pixels.

Run: python examples/mnist/main.py --device cuda
"""

import argparse
from copy import deepcopy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

import tracetorch as tt

EXAMPLE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = EXAMPLE_ROOT.parent / "data"


class PixelMemoryClassifier(tt.Module):
    def __init__(self, beta=0.99):
        super().__init__()
        self.memory = tt.snn.LI(1, beta=beta, beta_rank=0)
        self.readout = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, frame):
        # Every spatial location owns its own scalar memory; channels are features.
        return self.memory(frame.movedim(1, -1)).movedim(-1, 1)

    def classify(self):
        return self.readout(self.memory.mem.movedim(-1, 1))


def pixel_frames(images, order):
    """Reveal exactly one coordinate per step, including black pixels with value zero."""
    flat = images.flatten(1)
    for pixel in order:
        frame = torch.zeros_like(flat)
        frame[:, pixel] = flat[:, pixel]
        yield frame.view_as(images)


def get_dataloaders(data_root, batch_size, train_samples=0, test_samples=0, seed=0):
    source = datasets.MNIST(data_root, train=True, download=True, transform=transforms.ToTensor())
    test = datasets.MNIST(data_root, train=False, download=True, transform=transforms.ToTensor())
    indices = torch.randperm(len(source), generator=torch.Generator().manual_seed(seed)).tolist()
    # Reserve validation before applying optional development limits. Test data never selects weights.
    validation = Subset(source, indices[:5000])
    train_indices = indices[5000:]
    if train_samples:
        train_indices = train_indices[:train_samples]
    train = Subset(source, train_indices)
    if test_samples:
        test = Subset(test, list(range(min(test_samples, len(test)))))
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True,
                   generator=torch.Generator().manual_seed(seed)),
        DataLoader(validation, batch_size=batch_size),
        DataLoader(test, batch_size=batch_size),
    )


def forward_sequence(model, images, order, reset_each_step=False):
    model.reset_states()
    for frame in pixel_frames(images, order):
        if reset_each_step:
            model.reset_states()
        model(frame)
    # The classifier cannot access the original image, only the retained membrane.
    return model.classify()


def make_ema_model(model, decay):
    """Average parameters after updates while keeping sequence states independent."""
    def average(averaged, current, updates):
        return averaged.lerp(current, 1 - decay)

    return torch.optim.swa_utils.AveragedModel(model, avg_fn=average)


def run_epoch(model, dataloader, device, order, optimizer=None, description="Training", ema_model=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = entropy_sum = count = 0
    batches = tqdm(dataloader, desc=description, unit="batch") if training else dataloader
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = forward_sequence(model, images, order)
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
                                    H=f"{entropy_sum/count:.2f}b", beta=f"{model.memory.beta.item():.6f}",
                                    refresh=False)
    model.reset_states()
    return {"loss": loss_sum/count, "accuracy": correct/count, "entropy": entropy_sum/count}


def show_predictions(model, images, labels, device, order):
    model.eval()
    with torch.no_grad():
        probabilities = forward_sequence(model, images.to(device), order).softmax(-1).cpu()
        error = F.mse_loss(model.memory.mem.movedim(-1, 1).cpu(), images).item()
    model.reset_states()
    examples = [f"{label.item()} -> {row.argmax().item()} ({row.max().item():.0%})"
                for label, row in zip(labels, probabilities)]
    print("Validation digits: " + "; ".join(examples))
    print(f"Memory beta={model.memory.beta.item():.6f}; retained-image MSE={error:.5f}")
    return probabilities


def check_continuation(model, images, order, checkpoint, device):
    model.eval()
    model.reset_states()
    cursor = len(order) // 2
    frames = pixel_frames(images, order)
    with torch.no_grad():
        for _ in range(cursor):
            model(next(frames))
        torch.save({"states": model.save_states(), "images": images.cpu(),
                    "order": order, "cursor": cursor}, checkpoint.parent / "states.pt")
        for frame in frames:
            model(frame)
        expected = model.classify()
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        saved = torch.load(checkpoint.parent / "states.pt", map_location=device, weights_only=True)
        restored = PixelMemoryClassifier().to(device).eval()
        restored.load_state_dict(weights["weights"])
        restored.load_states(saved["states"])
        for frame in pixel_frames(saved["images"], saved["order"][saved["cursor"]:]):
            restored(frame)
        torch.testing.assert_close(restored.classify(), expected)
    model.reset_states()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--beta", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--memory-learning-rate", type=float, default=1e-2)
    parser.add_argument("--train-samples", type=int, default=0)
    parser.add_argument("--test-samples", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=EXAMPLE_ROOT / "checkpoints" / "model.pt")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not 0 < args.beta < 1:
        parser.error("counts must be positive and beta must be between zero and one")
    if min(args.train_samples, args.test_samples) < 0 or min(args.learning_rate, args.memory_learning_rate) <= 0:
        parser.error("sample limits must be nonnegative and learning rates positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    train, validation, test = get_dataloaders(args.data_root, args.batch_size,
                                            args.train_samples, args.test_samples, args.seed)
    order = torch.randperm(784, generator=torch.Generator().manual_seed(args.seed)).tolist()
    model = PixelMemoryClassifier(args.beta).to(args.device)
    ema_model = make_ema_model(model, args.ema_decay)
    # Weight decay on the raw decay would pull retention towards 0.5.
    optimizer = torch.optim.AdamW([
        {"params": model.readout.parameters(), "lr": args.learning_rate, "weight_decay": 1e-4},
        {"params": model.memory.parameters(), "lr": args.memory_learning_rate, "weight_decay": 0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    preview_images, preview_labels = next(iter(validation))
    preview_images, preview_labels = preview_images[:6], preview_labels[:6]
    run = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
           if key not in ("checkpoint", "data_root", "corpus", "device", "threads")}
    run.update(torch=str(torch.__version__), tracetorch=tt.__version__)
    history, best_loss = [], float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train, args.device, order, optimizer, f"Epoch {epoch}/{args.epochs}",
                             ema_model=ema_model)
        held_out = run_epoch(model, validation, args.device, order)
        ema_validation = run_epoch(ema_model.module, validation, args.device, order)
        candidate, selected_loss, weight_source = model, held_out["loss"], "online"
        if ema_validation["loss"] < selected_loss:
            candidate, selected_loss, weight_source = ema_model.module, ema_validation["loss"], "ema"
        scheduler.step()
        history.append({"train": training, "validation": held_out, "ema_validation": ema_validation,
                        "beta": model.memory.beta.item()})
        print(f"Validation: loss={held_out['loss']:.4f}, accuracy={held_out['accuracy']:.2%}, H={held_out['entropy']:.3f} bits")
        print(f"EMA validation: loss={ema_validation['loss']:.4f}, accuracy={ema_validation['accuracy']:.2%}, H={ema_validation['entropy']:.3f} bits")
        show_predictions(candidate, preview_images, preview_labels, args.device, order)
        if selected_loss < best_loss:
            best_loss = selected_loss
            torch.save({"run": run, "weights": deepcopy(candidate.state_dict()),
                        "training_weights": deepcopy(model.state_dict()),
                        "optimizer": optimizer.state_dict(), "weight_source": weight_source, "ema_decay": args.ema_decay,
                        "epoch": epoch, "order": order, "history": history}, args.checkpoint)
    best = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(best["weights"])
    final = run_epoch(model, test, args.device, order)
    print(f"Selected {best['weight_source']} weights from epoch {best['epoch']}: "
          f"test accuracy={final['accuracy']:.2%}, loss={final['loss']:.4f}")
    check_continuation(model, preview_images[:2].to(args.device), order, args.checkpoint, args.device)
    print(f"Weights: {args.checkpoint}; unfinished image: {args.checkpoint.parent / 'states.pt'}")


if __name__ == "__main__":
    main()
