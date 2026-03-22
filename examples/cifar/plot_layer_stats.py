import argparse
import csv
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def sanitize_filename(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9._-]+', '_', name)


def read_layer_stats(file_path: str, param: str, metric: str) -> Tuple[List[int], List[float]]:
    epochs = []
    values = []
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('param') != param:
                continue
            epochs.append(int(row['epoch']))
            values.append(float(row[metric]))
    return epochs, values


def aggregate_by_decay(log_dir: str, dataset: str, param: str, metric: str) -> Dict[str, List[List[float]]]:
    series = defaultdict(list)
    prefix = f"{dataset}_decay_"
    for name in os.listdir(log_dir):
        if not name.startswith(prefix):
            continue
        parts = name.split('_')
        if len(parts) < 5:
            continue
        decay_on = parts[2]
        stats_file = os.path.join(log_dir, name, 'layer_stats.csv')
        if not os.path.exists(stats_file):
            continue
        _, values = read_layer_stats(stats_file, param, metric)
        if values:
            series[decay_on].append(values)
    return series


def plot_layer(log_dir: str, dataset: str, param: str, metric: str, out_path: str) -> None:
    series = aggregate_by_decay(log_dir, dataset, param, metric)
    if not series:
        raise RuntimeError(f"No layer stats found for dataset={dataset}, param={param} under {log_dir}")

    plt.figure(figsize=(8, 5))
    for decay_on, runs in sorted(series.items()):
        min_len = min(len(r) for r in runs)
        runs = [r[:min_len] for r in runs]
        arr = np.array(runs)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        epochs = np.arange(1, min_len + 1)
        plt.plot(epochs, mean, label=f"{decay_on} (mean)")
        plt.fill_between(epochs, mean - std, mean + std, alpha=0.2)

    plt.title(f"{dataset.upper()} Layer '{param}' - {metric}")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot CIFAR per-layer y/z stats")
    parser.add_argument('--log-dir', type=str, default='cifar_logs', help='Log directory')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--param', type=str, required=True, help='Exact parameter name')
    parser.add_argument('--metric', type=str, default='z_norm',
                        choices=['x_norm', 'y_norm', 'z_norm', 'x_mean', 'x_std', 'y_mean', 'y_std', 'z_mean', 'z_std'])
    parser.add_argument('--out', type=str, default=None, help='Output png path')
    args = parser.parse_args()

    if args.out is None:
        fname = sanitize_filename(f"{args.dataset}_{args.param}_{args.metric}.png")
        out = os.path.join(args.log_dir, 'plots', fname)
    else:
        out = args.out

    plot_layer(args.log_dir, args.dataset, args.param, args.metric, out)
    print(f"Saved plot to: {out}")


if __name__ == '__main__':
    main()
