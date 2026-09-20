"""Train DW-GCN with a real held-out validation set."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = SCRIPT_DIR.parent / "artifacts"
DEFAULT_DATASET = ARTIFACT_DIR / "minpmst_dataset.pkl"
DEFAULT_MODEL = ARTIFACT_DIR / "gnn_model.pth"


class EdgeScoreGNN(torch.nn.Module):
    def __init__(self, in_channels: int = 1, hidden_channels: int = 64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2 + 3, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        edge_weight = 1.0 - edge_attr[:, 0]
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = self.conv2(x, edge_index, edge_weight)
        row, col = edge_index
        edge_features = torch.cat([x[row], x[col], edge_attr], dim=1)
        return self.edge_mlp(edge_features).view(-1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(path: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict) and "samples" in payload:
        return payload["samples"], payload.get("metadata", {})
    # Backward-compatible read; new experiments should use the certified format.
    if isinstance(payload, list):
        return payload, {"legacy_format": True}
    raise ValueError(f"Unsupported dataset format: {path}")


def to_pyg_data(samples: list[dict[str, object]]) -> list[Data]:
    data_list: list[Data] = []
    for sample in samples:
        edge_index_np = np.asarray(sample["edge_index"])
        num_nodes = int(edge_index_np.max() + 1)
        data = Data(
            x=torch.ones((num_nodes, 1), dtype=torch.float32),
            edge_index=torch.as_tensor(edge_index_np, dtype=torch.long),
            edge_attr=torch.as_tensor(np.asarray(sample["edge_attr"]), dtype=torch.float32),
            y=torch.as_tensor(np.asarray(sample["y"]), dtype=torch.float32),
            num_nodes=num_nodes,
        )
        data.instance_size = int(sample.get("N", num_nodes))
        data_list.append(data)
    return data_list


def stratified_split(data_list: list[Data], validation_ratio: float, seed: int) -> tuple[list[Data], list[Data]]:
    """Split within each graph size so every reported scale is represented."""
    grouped: dict[int, list[Data]] = defaultdict(list)
    for data in data_list:
        grouped[int(data.instance_size)].append(data)

    rng = random.Random(seed)
    train: list[Data] = []
    validation: list[Data] = []
    for size in sorted(grouped):
        group = grouped[size]
        rng.shuffle(group)
        n_validation = max(1, int(round(len(group) * validation_ratio)))
        validation.extend(group[:n_validation])
        train.extend(group[n_validation:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def edge_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    predicted = prediction >= 0.5
    positive = target >= 0.5
    tp = int((predicted & positive).sum().item())
    fp = int((predicted & ~positive).sum().item())
    fn = int((~predicted & positive).sum().item())
    correct = int((predicted == positive).sum().item())
    total = int(target.numel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": correct / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate(model: EdgeScoreGNN, loader: DataLoader, criterion: nn.Module) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_edges = 0
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            output = model(batch.x, batch.edge_index, batch.edge_attr)
            loss = criterion(output, batch.y)
            total_loss += float(loss.item()) * batch.y.numel()
            total_edges += batch.y.numel()
            predictions.append(output.cpu())
            targets.append(batch.y.cpu())
    metrics = edge_metrics(torch.cat(predictions), torch.cat(targets))
    metrics["loss"] = total_loss / total_edges
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260831)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    dataset_path = args.dataset.expanduser().resolve()
    model_path = args.model_output.expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found. Run step1 first: {dataset_path}")
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie in (0, 1).")

    raw_samples, dataset_metadata = load_dataset(dataset_path)
    if dataset_metadata.get("legacy_format"):
        raise RuntimeError(
            "The dataset uses the old uncertified format. Rerun step1_gen_data.py "
            "before training the publication model."
        )
    data_list = to_pyg_data(raw_samples)
    train_data, validation_data = stratified_split(data_list, args.validation_ratio, args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False)

    model = EdgeScoreGNN(in_channels=1, hidden_channels=args.hidden_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCELoss()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = model_path.with_name("training_history.csv")
    summary_path = model_path.with_name("training_summary.json")

    history: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    print(f"Training graphs: {len(train_data)}; validation graphs: {len(validation_data)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_edges = 0
        for batch in train_loader:
            optimizer.zero_grad()
            output = model(batch.x, batch.edge_index, batch.edge_attr)
            loss = criterion(output, batch.y)
            loss.backward()
            optimizer.step()
            total_train_loss += float(loss.item()) * batch.y.numel()
            total_train_edges += batch.y.numel()

        train_loss = total_train_loss / total_train_edges
        validation_metrics = evaluate(model, validation_loader, criterion)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
        }
        history.append(row)

        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": {"in_channels": 1, "hidden_channels": args.hidden_channels},
                    "training_config": {
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "validation_ratio": args.validation_ratio,
                        "seed": args.seed,
                    },
                    "dataset_metadata": dataset_metadata,
                    "best_epoch": best_epoch,
                    "best_validation_metrics": validation_metrics,
                },
                model_path,
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}: train_loss={train_loss:.6f}, "
                f"val_loss={validation_metrics['loss']:.6f}, val_f1={validation_metrics['f1']:.4f}"
            )

    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "dataset": str(dataset_path),
        "model": str(model_path),
        "train_graphs": len(train_data),
        "validation_graphs": len(validation_data),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_channels": args.hidden_channels,
            "learning_rate": args.learning_rate,
            "validation_ratio": args.validation_ratio,
            "seed": args.seed,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Best checkpoint (epoch {best_epoch}) saved to: {model_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
