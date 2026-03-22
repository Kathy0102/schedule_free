import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def read_epoch_results(file_path: str) -> Tuple[List[int], List[float], List[float], List[float], List[float]]:
    epochs = []
    acc = []
    x_norm = []
    y_norm = []
    z_norm = []
    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            acc.append(float(row['accuracy']))
            if 'x_norm' in row and 'y_norm' in row and 'z_norm' in row:
                x_norm.append(float(row['x_norm']))
                y_norm.append(float(row['y_norm']))
                z_norm.append(float(row['z_norm']))
    return epochs, acc, x_norm, y_norm, z_norm


def aggregate_by_decay(log_dir: str, dataset: str):
    series = defaultdict(list)
    norms = defaultdict(list)
    for name in os.listdir(log_dir):
        if not name.startswith(f"{dataset}_decay_"):
            continue
        parts = name.split('_')
        if len(parts) < 5:
            continue
        decay_on = parts[2]
        epoch_file = os.path.join(log_dir, name, 'epoch_results.csv')
        if not os.path.exists(epoch_file):
            continue
        _, acc, x_norm, y_norm, z_norm = read_epoch_results(epoch_file)
        series[decay_on].append(acc)
        if x_norm and y_norm and z_norm:
            norms[decay_on].append((x_norm, y_norm, z_norm))
    return series, norms


def plot_compare(log_dir: str, dataset: str, out_path: str, plot_norms: bool) -> None:
    series, norms = aggregate_by_decay(log_dir, dataset)
    if not series:
        raise RuntimeError(f"No runs found for dataset={dataset} under {log_dir}")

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

    title = f"{dataset.upper()} Test Accuracy"
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()

    if plot_norms and norms:
        plt.figure(figsize=(8, 5))
        for decay_on, runs in sorted(norms.items()):
            x_runs = [r[0] for r in runs]
            y_runs = [r[1] for r in runs]
            z_runs = [r[2] for r in runs]
            min_len = min(len(r) for r in x_runs)
            x_arr = np.array([r[:min_len] for r in x_runs])
            y_arr = np.array([r[:min_len] for r in y_runs])
            z_arr = np.array([r[:min_len] for r in z_runs])
            epochs = np.arange(1, min_len + 1)
            plt.plot(epochs, x_arr.mean(axis=0), label=f"{decay_on} x_norm")
            plt.plot(epochs, y_arr.mean(axis=0), linestyle='--', label=f"{decay_on} y_norm")
            plt.plot(epochs, z_arr.mean(axis=0), linestyle=':', label=f"{decay_on} z_norm")
        plt.title(f"{dataset.upper()} Sequence Norms")
        plt.xlabel("Epoch")
        plt.ylabel("L2 Norm")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        norms_path = out_path.replace('.png', '_norms.png')
        plt.savefig(norms_path)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot CIFAR decay comparison")
    parser.add_argument('--log-dir', type=str, default='cifar_logs', help='Log directory')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--out', type=str, default=None, help='Output png path')
    parser.add_argument('--plot-norms', action='store_true', default=False, help='Plot y/z norms')
    args = parser.parse_args()

    if args.out is None:
        out = os.path.join(args.log_dir, 'plots', f"{args.dataset}_decay_compare.png")
    else:
        out = args.out

    plot_compare(args.log_dir, args.dataset, out, args.plot_norms)
    print(f"Saved plot to: {out}")


if __name__ == '__main__':
    main()
