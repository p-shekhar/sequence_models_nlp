from __future__ import annotations

import datetime
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.helper.lstm_cli import parse_args
from src.helper.lstm_data import SPLITS, Vocabulary, build_dataloaders, create_provider
from src.helper.lstm_logging import run_with_tee_logging
from src.models.lstm import SimpleLSTMLanguageModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Metrics:
    loss: float
    perplexity: float


class LSTMTrainer:
    def __init__(
        self,
        model: SimpleLSTMLanguageModel,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    @staticmethod
    def _progress_line(
        *,
        phase: str,
        epoch: int,
        total_epochs: int,
        batch_idx: int,
        total_batches: int,
        loss_value: float,
        width: int = 28,
    ) -> str:
        ratio = 0.0 if total_batches <= 0 else batch_idx / total_batches
        filled = int(width * ratio)
        bar = "#" * filled + "-" * (width - filled)
        return (
            f"\r[{phase}] epoch {epoch:03d}/{total_epochs:03d} "
            f"[{bar}] {batch_idx:4d}/{total_batches:4d} "
            f"loss={loss_value:.4f}"
        )

    def train_epoch(
        self,
        loader: DataLoader[tuple[Tensor, Tensor]],
        *,
        epoch: int,
        total_epochs: int,
    ) -> Metrics:
        self.model.train()
        progress_stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        total_loss = 0.0
        total_examples = 0
        total_batches = max(len(loader), 1)
        for batch_idx, (context, target) in enumerate(loader, start=1):
            context = context.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(context), target)
            loss.backward()
            self.optimizer.step()
            batch_size = target.size(0)
            total_examples += batch_size
            total_loss += loss.item() * batch_size
            avg_loss = total_loss / max(total_examples, 1)
            progress_stream.write(
                self._progress_line(
                    phase="train",
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    loss_value=avg_loss,
                )
            )
            progress_stream.flush()
        progress_stream.write("\n")
        progress_stream.flush()
        avg_loss = total_loss / max(total_examples, 1)
        return Metrics(loss=avg_loss, perplexity=math.exp(avg_loss))

    @torch.inference_mode()
    def evaluate(
        self,
        loader: DataLoader[tuple[Tensor, Tensor]],
        *,
        epoch: int,
        total_epochs: int,
        phase: str = "valid",
    ) -> Metrics:
        self.model.eval()
        progress_stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        total_loss = 0.0
        total_examples = 0
        total_batches = max(len(loader), 1)
        for batch_idx, (context, target) in enumerate(loader, start=1):
            context = context.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            loss = self.criterion(self.model(context), target)
            batch_size = target.size(0)
            total_examples += batch_size
            total_loss += loss.item() * batch_size
            avg_loss = total_loss / max(total_examples, 1)
            progress_stream.write(
                self._progress_line(
                    phase=phase,
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    loss_value=avg_loss,
                )
            )
            progress_stream.flush()
        progress_stream.write("\n")
        progress_stream.flush()
        avg_loss = total_loss / max(total_examples, 1)
        return Metrics(loss=avg_loss, perplexity=math.exp(avg_loss))


def save_checkpoint(
    path: Path,
    model: SimpleLSTMLanguageModel,
    vocabulary: Vocabulary,
    args: object,
    best_valid: Metrics,
    test_metrics: Metrics,
    epoch_history: list[dict[str, float | int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "lstm",
        "model_state_dict": model.state_dict(),
        "model_config": {
            "vocab_size": model.vocab_size,
            "context_size": model.context_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "dropout": model.dropout,
        },
        "vocab": {
            "token_to_id": vocabulary.token_to_id,
            "id_to_token": vocabulary.id_to_token,
            "unk_token": vocabulary.unk_token,
        },
        "training_config": {
            "dataset": args.dataset,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "early_stopping_patience": args.early_stopping_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "seed": args.seed,
        },
        "metrics": {
            "best_valid_loss": best_valid.loss,
            "best_valid_ppl": best_valid.perplexity,
            "test_loss": test_metrics.loss,
            "test_ppl": test_metrics.perplexity,
            "epoch_history": epoch_history,
        },
    }
    torch.save(payload, path)


def _timestamped_path(path: Path, run_id: str) -> Path:
    if path.suffix:
        name = f"{path.stem}_{run_id}{path.suffix}"
    else:
        name = f"{path.name}_{run_id}"
    return path.with_name(name)


def _resolve_artifact_paths(args: object) -> None:
    run_id = getattr(args, "_run_id", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    args.save_path = _timestamped_path(args.save_path, run_id)
    args.metrics_path = _timestamped_path(args.metrics_path, run_id)


def _cuda_is_usable() -> tuple[bool, str | None]:
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    try:
        probe = torch.tensor([1.0], device="cuda")
        _ = (probe + 1).item()
        torch.cuda.synchronize()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        usable, reason = _cuda_is_usable()
        if not usable:
            raise RuntimeError(
                "Requested cuda but CUDA is not usable in this environment. "
                f"Details: {reason}"
            )
        return torch.device("cuda")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    usable, reason = _cuda_is_usable()
    if usable:
        return torch.device("cuda")
    print(
        "[warn] CUDA is detected but not usable for this PyTorch build. "
        f"Falling back to CPU. Details: {reason}"
    )
    return torch.device("cpu")


def run(args: object) -> int:
    _resolve_artifact_paths(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    print(f"[info] device={device}")

    provider = create_provider(args)
    raw_splits = provider.load_splits()
    for split in SPLITS:
        print(f"[info] {split} tokens={len(raw_splits[split])}")

    vocabulary = Vocabulary.build(raw_splits["train"])
    encoded_splits = {split: vocabulary.encode(tokens) for split, tokens in raw_splits.items()}
    print(f"[info] vocab_size={len(vocabulary)}")

    dataloaders = build_dataloaders(
        splits=encoded_splits,
        context_size=args.context_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    for split in SPLITS:
        print(f"[info] {split} examples={len(dataloaders[split].dataset)}")

    model = SimpleLSTMLanguageModel(
        vocab_size=len(vocabulary),
        context_size=args.context_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    trainer = LSTMTrainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=device,
    )

    best_valid = Metrics(loss=float("inf"), perplexity=float("inf"))
    best_state_dict: dict[str, Tensor] | None = None
    epochs_without_improvement = 0
    epoch_history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = trainer.train_epoch(
            dataloaders["train"],
            epoch=epoch,
            total_epochs=args.epochs,
        )
        valid_metrics = trainer.evaluate(
            dataloaders["valid"],
            epoch=epoch,
            total_epochs=args.epochs,
            phase="valid",
        )
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_ppl": train_metrics.perplexity,
                "valid_loss": valid_metrics.loss,
                "valid_ppl": valid_metrics.perplexity,
            }
        )
        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_metrics.loss:.4f} train_ppl={train_metrics.perplexity:.2f} "
            f"valid_loss={valid_metrics.loss:.4f} valid_ppl={valid_metrics.perplexity:.2f}"
        )
        if valid_metrics.loss < (best_valid.loss - args.early_stopping_min_delta):
            best_valid = valid_metrics
            best_state_dict = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if args.early_stopping_patience > 0 and (
                epochs_without_improvement >= args.early_stopping_patience
            ):
                print(
                    "[early-stop] "
                    f"no validation improvement for {epochs_without_improvement} epoch(s); "
                    f"patience={args.early_stopping_patience}"
                )
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    test_metrics = trainer.evaluate(
        dataloaders["test"],
        epoch=epoch_history[-1]["epoch"] if epoch_history else 0,
        total_epochs=args.epochs,
        phase="test",
    )
    print(f"[final] test_loss={test_metrics.loss:.4f} test_ppl={test_metrics.perplexity:.2f}")

    save_checkpoint(
        path=args.save_path,
        model=model,
        vocabulary=vocabulary,
        args=args,
        best_valid=best_valid,
        test_metrics=test_metrics,
        epoch_history=epoch_history,
    )
    print(f"[saved] checkpoint={args.save_path}")

    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "best_valid_loss": best_valid.loss,
        "best_valid_ppl": best_valid.perplexity,
        "test_loss": test_metrics.loss,
        "test_ppl": test_metrics.perplexity,
        "vocab_size": len(vocabulary),
        "context_size": args.context_size,
        "dataset": args.dataset,
        "model_type": "lstm",
        "epoch_history": epoch_history,
    }
    args.metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[saved] metrics={args.metrics_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args._run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    cli_argv = list(argv) if argv is not None else sys.argv[1:]
    return run_with_tee_logging(args=args, argv=cli_argv, run_fn=lambda: run(args))


if __name__ == "__main__":
    raise SystemExit(main())
