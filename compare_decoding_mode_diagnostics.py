import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _mean(values):
    return float(np.mean(values)) if values else float("nan")


def _mode_metrics(run_dir):
    summary = json.load(open(os.path.join(run_dir, "summary.json")))
    token_rows = _load_csv(os.path.join(run_dir, "token_entropy_rows.csv"))
    chunk_rows = _load_csv(os.path.join(run_dir, "chunk_diagnostics.csv"))
    rollout_rows = _load_csv(os.path.join(run_dir, "rollout_rows.csv"))

    boundary_rows = [r for r in token_rows if _int(r["token_pos"]) == 0]
    failure_boundary_entropy = [_float(r["entropy"]) for r in boundary_rows if _int(r["success"]) == 0]
    failure_boundary_margin = [_float(r["top1_margin"]) for r in boundary_rows if _int(r["success"]) == 0]

    # Failed-rollout entropy profile.
    positions = sorted({_int(r["token_pos"]) for r in token_rows})
    failure_profile = []
    for pos in positions:
        vals = [_float(r["entropy"]) for r in token_rows if (_int(r["token_pos"]) == pos and _int(r["success"]) == 0)]
        failure_profile.append(_mean(vals))

    # Late-rollout jitter: latter half of each rollout.
    num_chunks_map = {(r["task"], _int(r["rollout_idx"])): _int(r["num_chunks"]) for r in rollout_rows}
    late_chunk_jerks = []
    for row in chunk_rows:
        key = (row["task"], _int(row["rollout_idx"]))
        total_chunks = max(num_chunks_map.get(key, 0), 1)
        jerk = _float(row["chunk_action_jerk"])
        if math.isnan(jerk):
            continue
        if _int(row["chunk_index"]) >= total_chunks * 0.5:
            late_chunk_jerks.append(jerk)

    # Recovery proxy: among high-boundary-entropy chunks, how often does the entropy tail settle down.
    chunk_token_map = {}
    for row in token_rows:
        key = (row["task"], _int(row["rollout_idx"]), _int(row["chunk_index"]))
        chunk_token_map.setdefault(key, {})[_int(row["token_pos"])] = _float(row["entropy"])
    boundary_values = [tokens.get(0, float("nan")) for tokens in chunk_token_map.values() if 0 in tokens]
    threshold = float(np.quantile(boundary_values, 0.75)) if boundary_values else float("nan")
    recoveries = []
    for tokens in chunk_token_map.values():
        boundary_entropy = tokens.get(0)
        if boundary_entropy is None or math.isnan(boundary_entropy) or boundary_entropy < threshold:
            continue
        tail = [tokens[pos] for pos in sorted(tokens) if pos >= 5]
        early = [tokens[pos] for pos in sorted(tokens) if 1 <= pos <= 4]
        if not tail or not early:
            continue
        recoveries.append(float(np.mean(tail) < np.mean(early)))

    return {
        "summary": summary,
        "failure_profile": failure_profile,
        "positions": positions,
        "failure_boundary_entropy_mean": _mean(failure_boundary_entropy),
        "failure_boundary_margin_mean": _mean(failure_boundary_margin),
        "late_rollout_jerk_mean": _mean(late_chunk_jerks),
        "uncertain_chunk_recovery_rate": _mean(recoveries),
    }


def _bar_plot(labels, values, title, ylabel, save_path, colors=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _line_plot(labels, positions, profiles, title, ylabel, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, profile in zip(labels, profiles):
        ax.plot(positions, profile, marker="o", label=label)
    ax.set_title(title)
    ax.set_xlabel("Token Position In Skill Chunk")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run", action="append", required=True, help="label=/abs/path/to/run_dir")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    labels = []
    metrics = []
    for item in args.run:
        label, run_dir = item.split("=", 1)
        labels.append(label)
        metrics.append(_mode_metrics(run_dir))

    comparison_rows = []
    for label, metric in zip(labels, metrics):
        summary = metric["summary"]
        comparison_rows.append(
            {
                "mode": label,
                "success_rate": summary["success_rate_over_selected_tasks"],
                "failure_boundary_entropy_mean": metric["failure_boundary_entropy_mean"],
                "failure_boundary_top1_margin_mean": metric["failure_boundary_margin_mean"],
                "failure_boundary_jerk_mean": summary["failure_boundary_jerk_mean"],
                "late_rollout_jerk_mean": metric["late_rollout_jerk_mean"],
                "uncertain_chunk_recovery_rate": metric["uncertain_chunk_recovery_rate"],
                "soft_feedback_fraction": summary.get("soft_feedback_fraction", float("nan")),
                "soft_entry_fraction": summary.get("soft_entry_fraction", float("nan")),
                "anchor_injected_fraction": summary.get("anchor_injected_fraction", float("nan")),
                "forced_commit_fraction": summary.get("forced_commit_fraction", float("nan")),
                "tgca_gate_mean": summary.get("tgca_gate_mean", float("nan")),
            }
        )

    with open(os.path.join(args.output_dir, "decoding_mode_comparison.json"), "w") as f:
        json.dump(comparison_rows, f, indent=2)
    with open(os.path.join(args.output_dir, "decoding_mode_comparison.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    colors = ["#4C78A8", "#F58518", "#54A24B"][: len(labels)]
    _bar_plot(
        labels,
        [row["success_rate"] for row in comparison_rows],
        title="Success Rate Across Decoding Modes",
        ylabel="Success Rate",
        save_path=os.path.join(args.output_dir, "mode_success_rate.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["failure_boundary_entropy_mean"] for row in comparison_rows],
        title="Failed-Rollout Boundary Entropy",
        ylabel="Mean Boundary Token Entropy",
        save_path=os.path.join(args.output_dir, "mode_failure_boundary_entropy.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["late_rollout_jerk_mean"] for row in comparison_rows],
        title="Late-Rollout Action Instability",
        ylabel="Mean Chunk Jerk",
        save_path=os.path.join(args.output_dir, "mode_late_rollout_jerk.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["uncertain_chunk_recovery_rate"] for row in comparison_rows],
        title="Recovery After High-Entropy Boundary Chunks",
        ylabel="Recovery Rate",
        save_path=os.path.join(args.output_dir, "mode_uncertain_chunk_recovery.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["soft_feedback_fraction"] for row in comparison_rows],
        title="Soft-Feedback Usage Fraction",
        ylabel="Fraction Of Generated Tokens",
        save_path=os.path.join(args.output_dir, "mode_soft_feedback_fraction.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["anchor_injected_fraction"] for row in comparison_rows],
        title="Anchor Injection Fraction",
        ylabel="Fraction Of Generated Tokens",
        save_path=os.path.join(args.output_dir, "mode_anchor_injected_fraction.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["forced_commit_fraction"] for row in comparison_rows],
        title="Forced-Commit Fraction",
        ylabel="Fraction Of Generated Tokens",
        save_path=os.path.join(args.output_dir, "mode_forced_commit_fraction.png"),
        colors=colors,
    )
    _bar_plot(
        labels,
        [row["tgca_gate_mean"] for row in comparison_rows],
        title="TGCA Gate Mean",
        ylabel="Mean Gate Activation",
        save_path=os.path.join(args.output_dir, "mode_tgca_gate_mean.png"),
        colors=colors,
    )
    _line_plot(
        labels,
        metrics[0]["positions"],
        [metric["failure_profile"] for metric in metrics],
        title="Failed-Rollout Entropy Profile By Decoding Mode",
        ylabel="Mean Token Entropy",
        save_path=os.path.join(args.output_dir, "mode_failed_entropy_profile.png"),
    )


if __name__ == "__main__":
    main()
