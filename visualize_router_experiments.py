import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments")
DIAG = ROOT / "diagnosis"
OUT = ROOT / "visualizations" / "router_moe_comparison"

CONFLICT_PATHS = {
    "router_moe_v1": DIAG / "router_moe_short_conflict_v1" / "data.json",
    "router_moe_lb01_z1e3": DIAG / "router_moe_lb01_z1e3_conflict" / "data.json",
    "router_moe_lb01_z1e2": DIAG / "router_moe_lb01_z1e2_conflict" / "data.json",
}

USAGE_PATHS = {
    "router_moe_v1": DIAG / "router_moe_short_usage_v1" / "data.json",
    "router_moe_lb01_z1e3": DIAG / "router_moe_lb01_z1e3_usage" / "data.json",
    "router_moe_lb01_z1e2": DIAG / "router_moe_lb01_z1e2_usage" / "data.json",
}

ROLLOUT_PATHS = {
    "baseline_tramoe_full_v4": Path("/tmp/quest_eval_verify/evaluate/libero/LIBERO_OBJECT/quest_tramoe/tmp_stage1_reval_tramoe_full_v4/stage_1/data.json"),
    "router_moe_v1": ROOT / "evaluate/libero/LIBERO_OBJECT/quest_tramoe/router_moe_short_v1_eval10_verbose/cotracker_agentview_hi/0/stage_1/data.json",
    "router_moe_lb01_z1e3": ROOT / "evaluate/libero/LIBERO_OBJECT/quest_tramoe/router_moe_lb01_z1e3_eval10_verbose/cotracker_agentview_hi/0/stage_1/data.json",
    "router_moe_lb01_z1e2": ROOT / "evaluate/libero/LIBERO_OBJECT/quest_tramoe/router_moe_lb01_z1e2_eval10_verbose/cotracker_agentview_hi/0/stage_1/data.json",
}


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def save_summary(conflicts, usages, rollouts):
    summary = {"rollout": {}, "conflict_negative_rate": {}, "conflict_mean_cosine": {}, "usage_overall": {}}
    for name, payload in rollouts.items():
        summary["rollout"][name] = payload["rollout"]["overall_success_rate"]

    baseline = next(iter(conflicts.values()))["baseline"]["groups"]
    summary["conflict_negative_rate"]["baseline"] = {
        "head": baseline["head"]["negative_rate"],
        "hidden_feature": baseline["hidden_feature"]["negative_rate"],
    }
    summary["conflict_mean_cosine"]["baseline"] = {
        "head": baseline["head"]["mean_cosine"],
        "hidden_feature": baseline["hidden_feature"]["mean_cosine"],
    }
    for name, payload in conflicts.items():
        groups = payload["moe_adapted"]["groups"]
        summary["conflict_negative_rate"][name] = {k: v["negative_rate"] for k, v in groups.items()}
        summary["conflict_mean_cosine"][name] = {k: v["mean_cosine"] for k, v in groups.items()}

    for name, payload in usages.items():
        summary["usage_overall"][name] = payload["overall"]

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def plot_rollout_summary(rollouts):
    labels = list(rollouts.keys())
    values = [rollouts[k]["rollout"]["overall_success_rate"] for k in labels]
    plt.figure(figsize=(8, 5))
    colors = ["#5b6c8f", "#c96f4a", "#4f8f5b", "#8a6bbd"]
    bars = plt.bar(labels, values, color=colors[: len(labels)])
    plt.ylim(0, 1.0)
    plt.ylabel("Overall Success Rate")
    plt.title("Router Experiments Rollout Comparison")
    plt.xticks(rotation=15, ha="right")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(OUT / "rollout_success_comparison.png", dpi=220)
    plt.close()


def plot_conflict_negative_rates(conflicts):
    rows = [
        ("baseline", "head"),
        ("baseline", "hidden_feature"),
        ("router_moe_v1", "base"),
        ("router_moe_v1", "router"),
        ("router_moe_v1", "experts"),
        ("router_moe_v1", "hidden_feature"),
        ("router_moe_lb01_z1e3", "base"),
        ("router_moe_lb01_z1e3", "router"),
        ("router_moe_lb01_z1e3", "experts"),
        ("router_moe_lb01_z1e3", "hidden_feature"),
        ("router_moe_lb01_z1e2", "base"),
        ("router_moe_lb01_z1e2", "router"),
        ("router_moe_lb01_z1e2", "experts"),
        ("router_moe_lb01_z1e2", "hidden_feature"),
    ]
    values = []
    labels = []
    baseline_groups = next(iter(conflicts.values()))["baseline"]["groups"]
    for model_name, group_name in rows:
        if model_name == "baseline":
            metric = baseline_groups[group_name]["negative_rate"]
        else:
            metric = conflicts[model_name]["moe_adapted"]["groups"][group_name]["negative_rate"]
        values.append(metric)
        labels.append(f"{model_name}\n{group_name}")
    plt.figure(figsize=(14, 6))
    bars = plt.bar(np.arange(len(values)), values, color="#5b6c8f")
    plt.ylabel("Negative Cosine Rate")
    plt.title("Gradient Conflict Before / After Router Experiments")
    plt.xticks(np.arange(len(values)), labels, rotation=40, ha="right")
    plt.ylim(0, max(values) + 0.12)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "gradient_conflict_negative_rate_comparison.png", dpi=220)
    plt.close()


def plot_conflict_mean_cosine(conflicts):
    rows = [
        ("baseline", "head"),
        ("baseline", "hidden_feature"),
        ("router_moe_v1", "base"),
        ("router_moe_v1", "router"),
        ("router_moe_v1", "experts"),
        ("router_moe_v1", "hidden_feature"),
        ("router_moe_lb01_z1e3", "base"),
        ("router_moe_lb01_z1e3", "router"),
        ("router_moe_lb01_z1e3", "experts"),
        ("router_moe_lb01_z1e3", "hidden_feature"),
        ("router_moe_lb01_z1e2", "base"),
        ("router_moe_lb01_z1e2", "router"),
        ("router_moe_lb01_z1e2", "experts"),
        ("router_moe_lb01_z1e2", "hidden_feature"),
    ]
    values = []
    labels = []
    baseline_groups = next(iter(conflicts.values()))["baseline"]["groups"]
    for model_name, group_name in rows:
        if model_name == "baseline":
            metric = baseline_groups[group_name]["mean_cosine"]
        else:
            metric = conflicts[model_name]["moe_adapted"]["groups"][group_name]["mean_cosine"]
        values.append(metric)
        labels.append(f"{model_name}\n{group_name}")
    plt.figure(figsize=(14, 6))
    colors = ["#4f8f5b" if v >= 0 else "#c96f4a" for v in values]
    bars = plt.bar(np.arange(len(values)), values, color=colors)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.ylabel("Mean Cosine")
    plt.title("Gradient Alignment Before / After Router Experiments")
    plt.xticks(np.arange(len(values)), labels, rotation=40, ha="right")
    for bar, value in zip(bars, values):
        offset = 0.01 if value >= 0 else -0.03
        plt.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "gradient_conflict_mean_cosine_comparison.png", dpi=220)
    plt.close()


def plot_expert_top1_fraction(usages):
    labels = list(usages.keys())
    num_experts = usages[labels[0]]["overall"]["num_experts"]
    x = np.arange(num_experts)
    width = 0.22
    plt.figure(figsize=(9, 5))
    palette = ["#c96f4a", "#4f8f5b", "#8a6bbd"]
    for idx, name in enumerate(labels):
        frac = usages[name]["overall"]["top1_fraction"]
        plt.bar(x + (idx - 1) * width, frac, width=width, label=name, color=palette[idx])
    plt.xticks(x, [f"expert_{i}" for i in range(num_experts)])
    plt.ylabel("Top-1 Routing Fraction")
    plt.title("Overall Expert Occupancy Comparison")
    plt.ylim(0, 0.75)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "expert_top1_fraction_overall.png", dpi=220)
    plt.close()


def plot_expert_entropy(usages):
    labels = list(usages.keys())
    values = [usages[name]["overall"]["entropy_mean"] for name in labels]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=["#c96f4a", "#4f8f5b", "#8a6bbd"])
    plt.axhline(np.log(usages[labels[0]]["overall"]["num_experts"]), color="black", linestyle="--", linewidth=1)
    plt.ylabel("Mean Router Entropy")
    plt.title("Overall Router Entropy Comparison")
    plt.ylim(1.35, 1.39)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.001, f"{value:.4f}", ha="center")
    plt.tight_layout()
    plt.savefig(OUT / "expert_entropy_overall.png", dpi=220)
    plt.close()


def plot_per_task_heatmaps(usages):
    labels = list(usages.keys())
    tasks = [str(i) for i in range(10)]
    num_experts = usages[labels[0]]["overall"]["num_experts"]
    fig, axes = plt.subplots(1, len(labels), figsize=(15, 5), sharey=True)
    if len(labels) == 1:
        axes = [axes]
    for ax, name in zip(axes, labels):
        mat = np.array([usages[name]["per_task"][task]["top1_fraction"] for task in tasks], dtype=np.float64)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(0.75, mat.max()))
        ax.set_title(name)
        ax.set_xlabel("Expert")
        ax.set_xticks(range(num_experts))
        ax.set_xticklabels([f"E{i}" for i in range(num_experts)])
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels([f"T{task}" for task in tasks])
    axes[0].set_ylabel("Task")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Top-1 Fraction")
    fig.suptitle("Per-Task Expert Occupancy Heatmaps", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT / "expert_top1_fraction_per_task_heatmaps.png", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conflicts = {name: load_json(path) for name, path in CONFLICT_PATHS.items()}
    usages = {name: load_json(path) for name, path in USAGE_PATHS.items()}
    rollouts = {name: load_json(path) for name, path in ROLLOUT_PATHS.items()}

    save_summary(conflicts, usages, rollouts)
    plot_rollout_summary(rollouts)
    plot_conflict_negative_rates(conflicts)
    plot_conflict_mean_cosine(conflicts)
    plot_expert_top1_fraction(usages)
    plot_expert_entropy(usages)
    plot_per_task_heatmaps(usages)
    print(f"saved_visualizations={OUT}")


if __name__ == "__main__":
    main()
