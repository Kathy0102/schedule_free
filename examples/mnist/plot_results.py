import argparse
import csv
import os
from collections import defaultdict
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def read_epoch_results(file_path: str) -> Tuple[List[int], List[float]]:
    epochs = []
    acc = []
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            acc.append(float(row['accuracy']))
    return epochs, acc


def aggregate_by_decay(log_dir: str):
    series = defaultdict(list)
    for name in os.listdir(log_dir):
        if not name.startswith("decay_"):
            continue
        parts = name.split('_')
        if len(parts) < 3:
            continue
        decay_on = parts[1]
        epoch_file = os.path.join(log_dir, name, 'epoch_results.csv')
        if not os.path.exists(epoch_file):
            continue
        _, acc = read_epoch_results(epoch_file)
        series[decay_on].append(acc)
    return series


def plot_compare(log_dir: str, out_path: str) -> None:
    series = aggregate_by_decay(log_dir)
    if not series:
        raise RuntimeError(f"No runs found under {log_dir}")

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

    plt.title("MNIST Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot MNIST decay comparison")
    parser.add_argument('--log-dir', type=str, default='mnist_logs', help='Log directory')
    parser.add_argument('--out', type=str, default=None, help='Output png path')
    args = parser.parse_args()

    if args.out is None:
        out = os.path.join(args.log_dir, 'plots', 'mnist_decay_compare.png')
    else:
        out = args.out

    plot_compare(args.log_dir, out)
    print(f"Saved plot to: {out}")


if __name__ == '__main__':
    main()
