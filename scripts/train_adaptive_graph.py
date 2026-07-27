#!/usr/bin/env python3
"""Train Graph WaveNet-style adaptive node embeddings for one dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class DatasetSpec:
    raw_path: str
    node_count: int
    points_per_day: int
    supervised_start_days: int
    supervised_end_days: int | None


SPECS = {
    "pems08": DatasetSpec(
        "data/st_data/pems08/pems08.npz", 170, 288, -28, -17
    ),
    "sd": DatasetSpec(
        "data/st_data/sd/sd_his_2021.h5", 673, 288, -9, None
    ),
    "shenzhen": DatasetSpec(
        "data/st_data/shenzhen/sz-charge.npz", 247, 288, -28, -17
    ),
    "urbanev": DatasetSpec(
        "data/st_data/urbanev/urbanev-charge.npz", 275, 24, -50, -17
    ),
}

ALIASES = {"sz": "shenzhen", "sz_2022": "shenzhen", "sd_2021": "sd"}


def canonical_dataset(name: str) -> str:
    name = name.lower()
    return ALIASES.get(name, name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_raw_series(root: Path, dataset: str, spec: DatasetSpec) -> np.ndarray:
    path = root / spec.raw_path
    if not path.is_file():
        raise FileNotFoundError(f"[{dataset}] missing raw data: {path}")

    if path.suffix == ".h5":
        with h5py.File(path, "r") as handle:
            values = np.asarray(handle["t/block0_values"][:], dtype=np.float32)
    else:
        with np.load(path) as archive:
            values = np.asarray(archive["data"], dtype=np.float32)
        if values.ndim == 3:
            values = values[..., 0]

    if values.ndim != 2:
        raise ValueError(f"[{dataset}] expected 2-D data, got {values.shape}")
    if values.shape[1] == spec.node_count:
        series = values
    elif values.shape[0] == spec.node_count:
        series = values.T
    else:
        raise ValueError(
            f"[{dataset}] neither axis matches {spec.node_count} nodes: {values.shape}"
        )
    return interpolate_missing(series, dataset)


def interpolate_missing(series: np.ndarray, dataset: str) -> np.ndarray:
    if np.isfinite(series).all():
        return series
    result = series.copy()
    positions = np.arange(result.shape[0])
    for node in range(result.shape[1]):
        values = result[:, node]
        valid = np.isfinite(values)
        if not valid.any():
            raise ValueError(f"[{dataset}] node {node} has no finite observations")
        if not valid.all():
            result[:, node] = np.interp(positions, positions[valid], values[valid])
    return result


def supervised_slice(series: np.ndarray, spec: DatasetSpec) -> tuple[np.ndarray, int, int]:
    points = spec.points_per_day
    start = spec.supervised_start_days * points
    end = None if spec.supervised_end_days is None else spec.supervised_end_days * points
    selected = series[start:end]
    absolute_start = series.shape[0] + start
    absolute_end = series.shape[0] if end is None else series.shape[0] + end
    return selected, absolute_start, absolute_end


class WindowDataset(Dataset):
    def __init__(
        self,
        normalized_series: np.ndarray,
        starts: np.ndarray,
        input_length: int,
        horizon: int,
    ) -> None:
        self.series = torch.from_numpy(normalized_series)
        self.starts = starts.astype(np.int64, copy=False)
        self.input_length = input_length
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = int(self.starts[index])
        middle = start + self.input_length
        end = middle + self.horizon
        return self.series[start:middle], self.series[middle:end]


def graph_aggregate(x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    # adjacency[i, j] is the weight used by target node i to read source node j.
    return torch.einsum("ij,bcjt->bcit", adjacency, x)


class TemporalGraphBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        conv_args = dict(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
        )
        self.filter_conv = nn.Conv2d(**conv_args)
        self.gate_conv = nn.Conv2d(**conv_args)
        self.graph_mix = nn.Conv2d(channels * 3, channels, kernel_size=1)
        self.residual = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm2d(channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x, (self.left_padding, 0, 0, 0))
        temporal = torch.tanh(self.filter_conv(padded)) * torch.sigmoid(
            self.gate_conv(padded)
        )
        first_order = graph_aggregate(temporal, adjacency)
        second_order = graph_aggregate(first_order, adjacency)
        mixed = self.graph_mix(torch.cat((temporal, first_order, second_order), dim=1))
        mixed = F.dropout(mixed, p=self.dropout, training=self.training)
        return self.norm(mixed + self.residual(x))


class AdaptiveGraphWaveNet(nn.Module):
    def __init__(
        self,
        node_count: int,
        horizon: int,
        embedding_dim: int,
        channels: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.node_embeddings_1 = nn.Parameter(torch.empty(node_count, embedding_dim))
        self.node_embeddings_2 = nn.Parameter(torch.empty(node_count, embedding_dim))
        nn.init.xavier_uniform_(self.node_embeddings_1)
        nn.init.xavier_uniform_(self.node_embeddings_2)

        self.input_projection = nn.Conv2d(1, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            TemporalGraphBlock(channels, kernel_size=2, dilation=2**index, dropout=dropout)
            for index in range(layers)
        )
        self.output = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, horizon, kernel_size=1),
        )

    def adaptive_adjacency(self) -> torch.Tensor:
        logits = F.relu(self.node_embeddings_1 @ self.node_embeddings_2.T)
        return F.softmax(logits, dim=1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        # history: [batch, time, nodes]
        x = history.transpose(1, 2).unsqueeze(1)
        x = self.input_projection(x)
        adjacency = self.adaptive_adjacency()
        for block in self.blocks:
            x = block(x, adjacency)
        # [batch, horizon, nodes]
        return self.output(x[..., -1:]).squeeze(-1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean: float,
    std: float,
) -> dict[str, float]:
    model.eval()
    normalized_abs = 0.0
    original_abs = 0.0
    original_squared = 0.0
    count = 0
    for history, target in loader:
        history = history.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prediction = model(history)
        difference = prediction - target
        normalized_abs += difference.abs().sum().item()
        original_difference = difference * std
        original_abs += original_difference.abs().sum().item()
        original_squared += original_difference.square().sum().item()
        count += difference.numel()
    return {
        "loss": normalized_abs / count,
        "mae": original_abs / count,
        "rmse": math.sqrt(original_squared / count),
    }


def save_best(
    model: AdaptiveGraphWaveNet,
    output_dir: Path,
    dataset: str,
    args: argparse.Namespace,
    spec: DatasetSpec,
    mean: float,
    std: float,
    absolute_start: int,
    absolute_end: int,
    split_point: int,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        embedding_1 = model.node_embeddings_1.detach().float().cpu()
        embedding_2 = model.node_embeddings_2.detach().float().cpu()
        adjacency = model.adaptive_adjacency().detach().float().cpu()

    config = {
        "dataset": dataset,
        "node_count": spec.node_count,
        "points_per_day": spec.points_per_day,
        "input_length": args.input_length,
        "horizon": args.horizon,
        "embedding_dim": args.embedding_dim,
        "channels": args.channels,
        "layers": args.layers,
        "dropout": args.dropout,
        "normalization_mean": mean,
        "normalization_std": std,
        "supervised_absolute_start": absolute_start,
        "supervised_absolute_end": absolute_end,
        "train_split_point": split_point,
        "best_epoch": epoch,
        **metrics,
    }
    torch.save(
        {
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "E1": embedding_1,
            "E2": embedding_2,
            "A_adp": adjacency,
            "config": config,
        },
        output_dir / f"{dataset}_adaptive_graph.pt",
    )
    np.savez_compressed(
        output_dir / f"{dataset}_adaptive_graph.npz",
        E1=embedding_1.numpy(),
        E2=embedding_2.numpy(),
        A_adp=adjacency.numpy(),
    )
    with (output_dir / f"{dataset}_adaptive_graph.json").open("w") as handle:
        json.dump(config, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("data/adp_graph"))
    parser.add_argument("--input-length", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-windows", type=int)
    parser.add_argument("--max-val-windows", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = canonical_dataset(args.dataset)
    if dataset not in SPECS:
        raise ValueError(f"unsupported dataset {args.dataset!r}; choose from {sorted(SPECS)}")
    if not 0.0 < args.validation_ratio < 0.5:
        raise ValueError("--validation-ratio must be between 0 and 0.5")
    if min(args.input_length, args.horizon, args.epochs, args.batch_size) <= 0:
        raise ValueError("window lengths, epochs, and batch size must be positive")

    root = args.root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_path = output_dir / f"{dataset}_adaptive_graph.pt"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"output exists: {output_path}; pass --overwrite to replace it")

    set_seed(args.seed)
    spec = SPECS[dataset]
    full_series = load_raw_series(root, dataset, spec)
    series, absolute_start, absolute_end = supervised_slice(full_series, spec)
    minimum_points = args.input_length + args.horizon + 2
    if len(series) < minimum_points:
        raise ValueError(f"[{dataset}] supervised slice is too short: {len(series)}")

    split_point = int(len(series) * (1.0 - args.validation_ratio))
    train_starts = np.arange(0, split_point - args.input_length - args.horizon + 1)
    val_starts = np.arange(split_point - args.input_length, len(series) - args.input_length - args.horizon + 1)
    if args.max_train_windows is not None:
        train_starts = train_starts[: args.max_train_windows]
    if args.max_val_windows is not None:
        val_starts = val_starts[: args.max_val_windows]
    if len(train_starts) == 0 or len(val_starts) == 0:
        raise ValueError(f"[{dataset}] empty train or validation windows")

    mean = float(series[:split_point].mean())
    std = float(series[:split_point].std())
    if not math.isfinite(std) or std <= 0:
        raise ValueError(f"[{dataset}] invalid training standard deviation: {std}")
    normalized = np.ascontiguousarray((series - mean) / std, dtype=np.float32)

    train_dataset = WindowDataset(
        normalized, train_starts, args.input_length, args.horizon
    )
    val_dataset = WindowDataset(normalized, val_starts, args.input_length, args.horizon)
    generator = torch.Generator().manual_seed(args.seed)
    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_args
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = AdaptiveGraphWaveNet(
        node_count=spec.node_count,
        horizon=args.horizon,
        embedding_dim=args.embedding_dim,
        channels=args.channels,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    print(
        f"[{dataset}] device={device} full={full_series.shape} supervised={series.shape} "
        f"train_windows={len(train_dataset)} val_windows={len(val_dataset)} "
        f"mean={mean:.6f} std={std:.6f}",
        flush=True,
    )
    best_loss = math.inf
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_absolute = 0.0
        train_count = 0
        for history_batch, target_batch in train_loader:
            history_batch = history_batch.to(device, non_blocking=True)
            target_batch = target_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(history_batch)
            loss = F.l1_loss(prediction, target_batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[{dataset}] non-finite loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            train_absolute += loss.item() * target_batch.numel()
            train_count += target_batch.numel()

        metrics = evaluate(model, val_loader, device, mean, std)
        record = {
            "epoch": epoch,
            "train_loss": train_absolute / train_count,
            "val_loss": metrics["loss"],
            "val_mae": metrics["mae"],
            "val_rmse": metrics["rmse"],
        }
        history.append(record)
        print(
            f"[{dataset}] epoch={epoch:03d} train={record['train_loss']:.6f} "
            f"val={record['val_loss']:.6f} MAE={record['val_mae']:.4f} "
            f"RMSE={record['val_rmse']:.4f}",
            flush=True,
        )
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            stale_epochs = 0
            save_best(
                model,
                output_dir,
                dataset,
                args,
                spec,
                mean,
                std,
                absolute_start,
                absolute_end,
                split_point,
                epoch,
                metrics,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"[{dataset}] early stopping after {epoch} epochs", flush=True)
                break

    with (output_dir / f"{dataset}_training_history.json").open("w") as handle:
        json.dump(history, handle, indent=2)
    print(f"[{dataset}] saved best adaptive graph to {output_path}", flush=True)


if __name__ == "__main__":
    main()
