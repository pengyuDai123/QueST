import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_summary(path: Path):
    return json.loads(path.read_text())


def render_two_heatmaps(a, b, title_a, title_b, xlabel, ylabel, out_path, xlabels=None, ylabels=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, array, title in zip(axes, [a, b], [title_a, title_b]):
        im = ax.imshow(array, aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if xlabels is not None:
            ax.set_xticks(np.arange(len(xlabels)))
            ax.set_xticklabels(xlabels)
        if ylabels is not None:
            ax.set_yticks(np.arange(len(ylabels)))
            ax.set_yticklabels(ylabels)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_delta_heatmap(delta, title, xlabel, ylabel, out_path, xlabels=None, ylabels=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    vmax = np.abs(delta).max()
    im = ax.imshow(delta, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlabels is not None:
        ax.set_xticks(np.arange(len(xlabels)))
        ax.set_xticklabels(xlabels)
    if ylabels is not None:
        ax.set_yticks(np.arange(len(ylabels)))
        ax.set_yticklabels(ylabels)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_boundary_zoom(pos16, pos24, title, out_path):
    num_positions = pos16.shape[0]
    left_idx = list(range(min(4, num_positions)))
    right_idx = list(range(max(num_positions - 4, 0), num_positions))
    sel_idx = left_idx + [i for i in right_idx if i not in left_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, mat, epoch_label in zip(axes, [pos16, pos24], ["16 epoch", "24 epoch"]):
        for expert_idx in range(mat.shape[1]):
            ax.plot(sel_idx, mat[sel_idx, expert_idx], marker="o", label=f"expert {expert_idx}")
        ax.set_title(f"{title} {epoch_label}")
        ax.set_xlabel("token position")
        ax.set_xticks(sel_idx)
    axes[0].set_ylabel("mean routing probability")
    axes[1].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-16", required=True)
    parser.add_argument("--summary-24", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    summary16 = load_summary(Path(args.summary_16))
    summary24 = load_summary(Path(args.summary_24))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for layer_name in summary16.keys():
        s16 = summary16[layer_name]
        s24 = summary24[layer_name]
        layer_slug = layer_name.replace(".", "_")

        task_prob_16 = np.array(s16["task_prob_matrix"], dtype=np.float64)
        task_prob_24 = np.array(s24["task_prob_matrix"], dtype=np.float64)
        pos_prob_16 = np.array(s16["position_prob_matrix"], dtype=np.float64)
        pos_prob_24 = np.array(s24["position_prob_matrix"], dtype=np.float64)
        boundary_16 = np.array(s16["boundary_matrix"], dtype=np.float64)
        boundary_24 = np.array(s24["boundary_matrix"], dtype=np.float64)

        expert_labels = [f"e{i}" for i in range(task_prob_16.shape[1])]
        task_labels = [f"task_{i}" for i in range(task_prob_16.shape[0])]
        pos_labels = [str(i) for i in range(pos_prob_16.shape[0])]

        render_two_heatmaps(
            task_prob_16,
            task_prob_24,
            title_a=f"{layer_name} task prob 16 epoch",
            title_b=f"{layer_name} task prob 24 epoch",
            xlabel="expert",
            ylabel="task",
            out_path=out_dir / f"{layer_slug}_task_prob_compare.png",
            xlabels=expert_labels,
            ylabels=task_labels,
        )
        render_delta_heatmap(
            task_prob_24 - task_prob_16,
            title=f"{layer_name} task prob delta (24 - 16)",
            xlabel="expert",
            ylabel="task",
            out_path=out_dir / f"{layer_slug}_task_prob_delta.png",
            xlabels=expert_labels,
            ylabels=task_labels,
        )
        render_two_heatmaps(
            pos_prob_16,
            pos_prob_24,
            title_a=f"{layer_name} position prob 16 epoch",
            title_b=f"{layer_name} position prob 24 epoch",
            xlabel="expert",
            ylabel="position",
            out_path=out_dir / f"{layer_slug}_position_prob_compare.png",
            xlabels=expert_labels,
            ylabels=pos_labels,
        )
        render_delta_heatmap(
            pos_prob_24 - pos_prob_16,
            title=f"{layer_name} position prob delta (24 - 16)",
            xlabel="expert",
            ylabel="position",
            out_path=out_dir / f"{layer_slug}_position_prob_delta.png",
            xlabels=expert_labels,
            ylabels=pos_labels,
        )
        render_two_heatmaps(
            boundary_16,
            boundary_24,
            title_a=f"{layer_name} boundary usage 16 epoch",
            title_b=f"{layer_name} boundary usage 24 epoch",
            xlabel="expert",
            ylabel="segment",
            out_path=out_dir / f"{layer_slug}_boundary_compare.png",
            xlabels=expert_labels,
            ylabels=["start", "interior", "end"],
        )
        render_boundary_zoom(
            pos_prob_16,
            pos_prob_24,
            title=layer_name,
            out_path=out_dir / f"{layer_slug}_boundary_zoom_compare.png",
        )


if __name__ == "__main__":
    main()
