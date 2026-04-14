#!/usr/bin/env python3
"""
Offline analysis for CoTracker point selection with weak region supervision.

This script does not change the model. It reads LIBERO-style HDF5 demos that
already contain `tracks/<camera>` and low-dimensional observations such as
`ee_pos` and `gripper_states`, then:

1. Estimates a weak contact frame from gripper motion and scene motion.
2. Scores each track as executor-like, object-like, contact-like, or background-like.
3. Selects a diverse subset of tracks with fixed per-region quotas.
4. Saves JSON summaries and overlay figures for quick inspection.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np


EPS = 1e-8


@dataclass
class DemoData:
    file_path: Path
    demo_key: str
    tracks: np.ndarray
    images: np.ndarray
    first_frame: np.ndarray
    ee_pos: np.ndarray
    gripper_states: np.ndarray
    image_height: int
    image_width: int


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    window = min(window, x.shape[0])
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    x_pad = np.pad(x, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(x_pad, kernel, mode="valid")


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    std = x.std()
    if std < EPS:
        return np.zeros_like(x)
    return (x - x.mean()) / std


def safe_corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        return 0.0
    if a.std() < EPS or b.std() < EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def reference_double_grid(num_points: int) -> np.ndarray | None:
    n = int(np.sqrt(num_points / 2))
    if 2 * n * n != num_points:
        return None
    grid1 = np.linspace(0.05, 0.85, n, dtype=np.float32)
    grid2 = np.linspace(0.15, 0.95, n, dtype=np.float32)
    u1, v1 = np.meshgrid(grid1, grid1)
    u2, v2 = np.meshgrid(grid2, grid2)
    pts1 = np.stack([u1.reshape(-1), v1.reshape(-1)], axis=-1)
    pts2 = np.stack([u2.reshape(-1), v2.reshape(-1)], axis=-1)
    return np.concatenate([pts1, pts2], axis=0)


def ensure_pixel_tracks(tracks: np.ndarray, width: int, height: int) -> np.ndarray:
    tracks = np.asarray(tracks, dtype=np.float32)
    if tracks.ndim != 3 or tracks.shape[-1] < 2:
        raise ValueError(f"Expected tracks with shape (T, N, 2+), got {tracks.shape}")
    xy = tracks[..., :2].copy()
    if np.nanmax(np.abs(xy)) <= 1.5:
        xy[..., 0] *= float(width)
        xy[..., 1] *= float(height)
    return xy


def baseline_grid_selection(tracks_px: np.ndarray, num_points: int) -> np.ndarray:
    t, n, _ = tracks_px.shape
    if n <= num_points:
        return np.arange(n, dtype=np.int64)
    ref = reference_double_grid(num_points)
    if ref is None:
        return np.linspace(0, n - 1, num_points, dtype=np.int64)
    first_points = tracks_px[0].astype(np.float32).copy()
    norm = np.stack(
        [
            first_points[:, 0] / max(np.max(first_points[:, 0]), 1e-6),
            first_points[:, 1] / max(np.max(first_points[:, 1]), 1e-6),
        ],
        axis=-1,
    )
    dist = np.linalg.norm(norm[:, None, :] - ref[None, :, :], axis=-1)
    return np.argmin(dist, axis=0).astype(np.int64)


def load_demo(file_path: Path, demo_key: str, track_key: str, image_key: str) -> DemoData:
    with h5py.File(file_path, "r") as f:
        demo = f["data"][demo_key]
        tracks = np.asarray(demo["tracks"][track_key], dtype=np.float32)
        images = np.asarray(demo["obs"][image_key], dtype=np.uint8)
        ee_pos = np.asarray(demo["obs"]["ee_pos"], dtype=np.float32)
        gripper_states = np.asarray(demo["obs"]["gripper_states"], dtype=np.float32)
    height, width = images.shape[1], images.shape[2]
    return DemoData(
        file_path=file_path,
        demo_key=demo_key,
        tracks=tracks,
        images=images,
        first_frame=images[0],
        ee_pos=ee_pos,
        gripper_states=gripper_states,
        image_height=height,
        image_width=width,
    )


def estimate_contact_frame(tracks_px: np.ndarray, ee_pos: np.ndarray, gripper_states: np.ndarray) -> Tuple[int, Dict[str, List[float]]]:
    track_speed = np.linalg.norm(np.diff(tracks_px, axis=0), axis=-1)  # (T-1, N)
    scene_motion = np.median(track_speed, axis=1)
    scene_motion = moving_average(scene_motion, window=5)
    motion_surge = np.concatenate([[0.0], np.maximum(0.0, np.diff(scene_motion))])

    ee_speed = np.linalg.norm(np.diff(ee_pos, axis=0), axis=-1)
    ee_speed = moving_average(ee_speed, window=5)

    grip_open = np.mean(np.abs(gripper_states), axis=-1)
    grip_change = np.abs(np.diff(grip_open))
    grip_change = moving_average(grip_change, window=5)

    combined = zscore(motion_surge) + 0.75 * zscore(grip_change) + 0.25 * zscore(ee_speed)
    if combined.shape[0] > 4:
        combined[:2] = combined.min() - 1.0
        combined[-2:] = combined.min() - 1.0
    contact_frame = int(np.argmax(combined) + 1)
    diagnostics = {
        "combined": combined.tolist(),
        "motion_surge": motion_surge.tolist(),
        "grip_change": grip_change.tolist(),
        "ee_speed": ee_speed.tolist(),
    }
    return contact_frame, diagnostics


def compute_track_features(
    tracks_px: np.ndarray,
    ee_pos: np.ndarray,
    gripper_states: np.ndarray,
    contact_frame: int,
    contact_window: int,
) -> Dict[str, np.ndarray]:
    t, n, _ = tracks_px.shape
    speed = np.linalg.norm(np.diff(tracks_px, axis=0), axis=-1)
    accel = np.abs(np.diff(speed, axis=0))
    total_motion = speed.mean(axis=0)

    ee_speed = np.linalg.norm(np.diff(ee_pos, axis=0), axis=-1)
    grip_open = np.mean(np.abs(gripper_states), axis=-1)
    grip_change = np.abs(np.diff(grip_open))

    pre_end = max(1, min(contact_frame, t - 1))
    post_begin = max(0, min(contact_frame, t - 2))
    win_begin = max(0, min(contact_frame - contact_window, t - 2))
    win_end = max(win_begin + 1, min(contact_frame + contact_window, t - 1))

    pre_motion = speed[:pre_end].mean(axis=0)
    post_motion = speed[post_begin:].mean(axis=0)
    contact_motion = speed[win_begin:win_end].mean(axis=0)
    contact_accel = accel[max(0, win_begin - 1): max(1, win_end - 1)].mean(axis=0)

    onset = np.zeros(n, dtype=np.float32)
    persistence = np.zeros(n, dtype=np.float32)
    smoothness = np.zeros(n, dtype=np.float32)
    ee_corr = np.zeros(n, dtype=np.float32)
    grip_corr = np.zeros(n, dtype=np.float32)
    for idx in range(n):
        s = speed[:, idx]
        threshold = max(np.percentile(s, 70) * 0.35, 0.5)
        active = np.where(s > threshold)[0]
        onset[idx] = float(active[0]) if active.size > 0 else float(t - 1)
        persistence[idx] = float(np.mean(s > threshold))
        smoothness[idx] = -float(np.mean(np.abs(np.diff(s)))) if s.shape[0] > 1 else 0.0
        ee_corr[idx] = safe_corrcoef(s, ee_speed)
        grip_corr[idx] = safe_corrcoef(s, grip_change)

    onset_closeness = np.exp(-np.abs(onset - float(contact_frame)) / max(float(contact_window), 1.0))
    earlyness = 1.0 - np.clip(onset / max(float(t - 1), 1.0), 0.0, 1.0)
    post_pre_delta = post_motion - pre_motion

    return {
        "total_motion": total_motion,
        "pre_motion": pre_motion,
        "post_motion": post_motion,
        "contact_motion": contact_motion,
        "contact_accel": contact_accel,
        "onset": onset,
        "onset_closeness": onset_closeness,
        "earlyness": earlyness,
        "persistence": persistence,
        "smoothness": smoothness,
        "ee_corr": ee_corr,
        "grip_corr": grip_corr,
        "post_pre_delta": post_pre_delta,
    }


def score_tracks(features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    executor = (
        1.00 * zscore(features["pre_motion"])
        + 0.90 * zscore(features["earlyness"])
        + 0.75 * zscore(features["persistence"])
        + 0.50 * zscore(features["ee_corr"])
        + 0.20 * zscore(features["smoothness"])
        - 0.35 * zscore(features["post_pre_delta"])
    )
    obj = (
        0.95 * zscore(features["post_motion"])
        + 1.00 * zscore(features["post_pre_delta"])
        + 0.80 * zscore(features["onset_closeness"])
        + 0.30 * zscore(features["grip_corr"])
        - 0.40 * zscore(features["earlyness"])
    )
    contact = (
        1.00 * zscore(features["contact_motion"])
        + 0.90 * zscore(features["contact_accel"])
        + 1.00 * zscore(features["onset_closeness"])
        + 0.55 * zscore(features["grip_corr"])
        + 0.25 * zscore(features["ee_corr"])
    )
    background = (
        -1.10 * zscore(features["total_motion"])
        - 0.60 * zscore(features["contact_motion"])
        - 0.50 * zscore(np.abs(features["ee_corr"]))
        - 0.40 * zscore(features["persistence"])
        + 0.50 * zscore(features["smoothness"])
    )
    return {
        "executor": executor,
        "object": obj,
        "contact": contact,
        "background": background,
    }


def greedy_diverse_select(
    scores: np.ndarray,
    coords: np.ndarray,
    count: int,
    taken: set[int],
    min_dist: float,
) -> List[int]:
    order = np.argsort(scores)[::-1]
    selected: List[int] = []
    for idx in order:
        idx = int(idx)
        if idx in taken:
            continue
        if selected:
            chosen = coords[np.array(selected, dtype=np.int64)]
            dist = np.linalg.norm(chosen - coords[idx], axis=-1)
            if np.min(dist) < min_dist:
                continue
        selected.append(idx)
        taken.add(idx)
        if len(selected) >= count:
            return selected

    for idx in order:
        idx = int(idx)
        if idx in taken:
            continue
        selected.append(idx)
        taken.add(idx)
        if len(selected) >= count:
            break
    return selected


def select_region_tracks(
    tracks_px: np.ndarray,
    scores: Dict[str, np.ndarray],
    contact_frame: int,
    counts: Dict[str, int],
    min_dist: float,
) -> Dict[str, List[int]]:
    taken: set[int] = set()
    selected: Dict[str, List[int]] = {}
    anchors = {
        "executor": tracks_px[min(contact_frame, tracks_px.shape[0] - 1)],
        "object": tracks_px[min(contact_frame, tracks_px.shape[0] - 1)],
        "contact": tracks_px[min(contact_frame, tracks_px.shape[0] - 1)],
        "background": tracks_px[0],
    }
    for region in ["executor", "object", "contact", "background"]:
        selected[region] = greedy_diverse_select(
            scores=scores[region],
            coords=anchors[region],
            count=counts.get(region, 0),
            taken=taken,
            min_dist=min_dist,
        )
    return selected


def summarize_selection(
    selected: Dict[str, List[int]],
    scores: Dict[str, np.ndarray],
    features: Dict[str, np.ndarray],
    baseline_idx: np.ndarray,
) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "regions": {},
        "baseline_indices": baseline_idx.astype(int).tolist(),
    }
    for region, idxs in selected.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        region_info = {
            "indices": idx_arr.astype(int).tolist(),
            "mean_score": float(scores[region][idx_arr].mean()) if idx_arr.size else 0.0,
            "mean_total_motion": float(features["total_motion"][idx_arr].mean()) if idx_arr.size else 0.0,
            "mean_contact_motion": float(features["contact_motion"][idx_arr].mean()) if idx_arr.size else 0.0,
            "mean_ee_corr": float(features["ee_corr"][idx_arr].mean()) if idx_arr.size else 0.0,
            "mean_grip_corr": float(features["grip_corr"][idx_arr].mean()) if idx_arr.size else 0.0,
        }
        summary["regions"][region] = region_info

    base = np.asarray(baseline_idx, dtype=np.int64)
    summary["baseline_stats"] = {
        "mean_total_motion": float(features["total_motion"][base].mean()),
        "mean_contact_motion": float(features["contact_motion"][base].mean()),
        "mean_ee_corr": float(features["ee_corr"][base].mean()),
        "mean_grip_corr": float(features["grip_corr"][base].mean()),
    }
    return summary


def build_aggregate_stats(aggregate: List[Dict[str, object]]) -> Dict[str, object]:
    regions = ["executor", "object", "contact", "background"]
    metrics = ["mean_total_motion", "mean_contact_motion", "mean_ee_corr", "mean_grip_corr", "mean_score"]

    stats: Dict[str, object] = {
        "num_demos": len(aggregate),
        "regions": {},
        "baseline": {},
        "contact_frames": [int(item["contact_frame"]) for item in aggregate],
        "demo_names": [f"{Path(item['file_path']).stem}:{item['demo_key']}" for item in aggregate],
    }

    for region in regions:
        stats["regions"][region] = {}
        for metric in metrics:
            values = [float(item["regions"][region][metric]) for item in aggregate]
            stats["regions"][region][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": values,
            }

    baseline_metrics = ["mean_total_motion", "mean_contact_motion", "mean_ee_corr", "mean_grip_corr"]
    for metric in baseline_metrics:
        values = [float(item["baseline_stats"][metric]) for item in aggregate]
        stats["baseline"][metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values,
        }

    improvement = {}
    for region in ["executor", "object", "contact"]:
        improvement[region] = {}
        for metric in baseline_metrics:
            values = [
                float(item["regions"][region][metric]) - float(item["baseline_stats"][metric])
                for item in aggregate
            ]
            improvement[region][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": values,
            }
    stats["improvement_vs_baseline"] = improvement
    return stats


def plot_metric_bars(stats: Dict[str, object], out_path: Path) -> None:
    regions = ["executor", "object", "contact", "background", "baseline"]
    region_colors = {
        "executor": "#1f77b4",
        "object": "#ff7f0e",
        "contact": "#d62728",
        "background": "#2ca02c",
        "baseline": "#9467bd",
    }
    metric_specs = [
        ("mean_total_motion", "Avg Track Motion"),
        ("mean_contact_motion", "Avg Contact-Window Motion"),
        ("mean_ee_corr", "Avg EE Correlation"),
        ("mean_grip_corr", "Avg Gripper Correlation"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.reshape(-1)
    for ax, (metric, title) in zip(axes, metric_specs):
        means = []
        stds = []
        for region in regions:
            if region == "baseline":
                means.append(stats["baseline"][metric]["mean"])
                stds.append(stats["baseline"][metric]["std"])
            else:
                means.append(stats["regions"][region][metric]["mean"])
                stds.append(stats["regions"][region][metric]["std"])
        xs = np.arange(len(regions))
        ax.bar(xs, means, yerr=stds, color=[region_colors[r] for r in regions], alpha=0.9, capsize=4)
        ax.set_xticks(xs, regions, rotation=15)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_improvement_vs_baseline(stats: Dict[str, object], out_path: Path) -> None:
    regions = ["executor", "object", "contact"]
    region_colors = {
        "executor": "#1f77b4",
        "object": "#ff7f0e",
        "contact": "#d62728",
    }
    metric_specs = [
        ("mean_total_motion", "Motion Gain vs Baseline"),
        ("mean_contact_motion", "Contact-Motion Gain vs Baseline"),
        ("mean_ee_corr", "EE-Corr Gain vs Baseline"),
        ("mean_grip_corr", "Grip-Corr Gain vs Baseline"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.reshape(-1)
    for ax, (metric, title) in zip(axes, metric_specs):
        xs = np.arange(len(regions))
        means = [stats["improvement_vs_baseline"][r][metric]["mean"] for r in regions]
        stds = [stats["improvement_vs_baseline"][r][metric]["std"] for r in regions]
        ax.bar(xs, means, yerr=stds, color=[region_colors[r] for r in regions], alpha=0.9, capsize=4)
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.set_xticks(xs, regions)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_contact_frames(stats: Dict[str, object], out_path: Path) -> None:
    frames = np.asarray(stats["contact_frames"], dtype=np.int64)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(frames, bins=min(12, max(4, len(frames))), color="#4c78a8", alpha=0.85)
    axes[0].set_title("Estimated Contact Frame Distribution")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].plot(np.arange(len(frames)), frames, marker="o", color="#f58518")
    axes[1].set_title("Contact Frame per Demo")
    axes[1].set_xlabel("Demo Index")
    axes[1].set_ylabel("Estimated Contact Frame")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_demo_region_heatmap(aggregate: List[Dict[str, object]], out_path: Path) -> None:
    demo_names = [f"{Path(item['file_path']).stem}:{item['demo_key']}" for item in aggregate]
    rows = ["executor", "object", "contact", "background", "baseline"]
    heat = np.zeros((len(rows), len(aggregate)), dtype=np.float32)
    for j, item in enumerate(aggregate):
        heat[0, j] = float(item["regions"]["executor"]["mean_ee_corr"])
        heat[1, j] = float(item["regions"]["object"]["mean_contact_motion"])
        heat[2, j] = float(item["regions"]["contact"]["mean_contact_motion"])
        heat[3, j] = float(item["regions"]["background"]["mean_total_motion"])
        heat[4, j] = float(item["baseline_stats"]["mean_ee_corr"])

    fig, ax = plt.subplots(figsize=(max(8, len(aggregate) * 1.2), 4.8))
    im = ax.imshow(heat, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xticks(np.arange(len(demo_names)), [name.split(":")[0].replace("_demo", "") for name in demo_names], rotation=45, ha="right")
    ax.set_title("Per-Demo Region Metrics Heatmap")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Metric Value")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_markdown_report(aggregate: List[Dict[str, object]], stats: Dict[str, object], output_dir: Path) -> None:
    def fmt(val: float) -> str:
        return f"{val:.3f}"

    lines: List[str] = []
    lines.append("# Track Region Analysis Report")
    lines.append("")
    lines.append(f"- Demos analyzed: `{stats['num_demos']}`")
    lines.append(f"- Estimated contact frames: `{stats['contact_frames']}`")
    lines.append("")
    lines.append("## Aggregate Figures")
    lines.append("")
    lines.append(f"![Region metrics](aggregate_region_metrics.png)")
    lines.append("")
    lines.append(f"![Improvement vs baseline](aggregate_improvement_vs_baseline.png)")
    lines.append("")
    lines.append(f"![Contact frames](aggregate_contact_frames.png)")
    lines.append("")
    lines.append(f"![Per-demo heatmap](aggregate_demo_heatmap.png)")
    lines.append("")
    lines.append("## Region Means")
    lines.append("")
    lines.append("| Region | Motion | Contact Motion | EE Corr | Grip Corr | Score |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for region in ["executor", "object", "contact", "background"]:
        region_stats = stats["regions"][region]
        lines.append(
            "| {region} | {motion} | {contact} | {ee} | {grip} | {score} |".format(
                region=region,
                motion=fmt(region_stats["mean_total_motion"]["mean"]),
                contact=fmt(region_stats["mean_contact_motion"]["mean"]),
                ee=fmt(region_stats["mean_ee_corr"]["mean"]),
                grip=fmt(region_stats["mean_grip_corr"]["mean"]),
                score=fmt(region_stats["mean_score"]["mean"]),
            )
        )
    lines.append(
        "| baseline | {motion} | {contact} | {ee} | {grip} | - |".format(
            motion=fmt(stats["baseline"]["mean_total_motion"]["mean"]),
            contact=fmt(stats["baseline"]["mean_contact_motion"]["mean"]),
            ee=fmt(stats["baseline"]["mean_ee_corr"]["mean"]),
            grip=fmt(stats["baseline"]["mean_grip_corr"]["mean"]),
        )
    )
    lines.append("")
    lines.append("## Improvement vs Baseline")
    lines.append("")
    lines.append("| Region | Motion Gain | Contact-Motion Gain | EE-Corr Gain | Grip-Corr Gain |")
    lines.append("|---|---:|---:|---:|---:|")
    for region in ["executor", "object", "contact"]:
        imp = stats["improvement_vs_baseline"][region]
        lines.append(
            "| {region} | {motion} | {contact} | {ee} | {grip} |".format(
                region=region,
                motion=fmt(imp["mean_total_motion"]["mean"]),
                contact=fmt(imp["mean_contact_motion"]["mean"]),
                ee=fmt(imp["mean_ee_corr"]["mean"]),
                grip=fmt(imp["mean_grip_corr"]["mean"]),
            )
        )
    lines.append("")
    lines.append("## Per-Demo Outputs")
    lines.append("")
    for item in aggregate:
        stem = Path(item["file_path"]).stem
        demo_key = item["demo_key"]
        rel_overlay = f"{stem}/{demo_key}/selection_overlay.png"
        lines.append(f"### `{stem}` / `{demo_key}`")
        lines.append("")
        lines.append(f"- Contact frame: `{item['contact_frame']}`")
        lines.append(f"- Tracks: `{item['num_tracks']}`")
        lines.append(f"- Overlay: [{rel_overlay}]({rel_overlay})")
        lines.append("")

    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def generate_batch_report(aggregate: List[Dict[str, object]], output_dir: Path) -> Dict[str, object]:
    stats = build_aggregate_stats(aggregate)
    plot_metric_bars(stats, output_dir / "aggregate_region_metrics.png")
    plot_improvement_vs_baseline(stats, output_dir / "aggregate_improvement_vs_baseline.png")
    plot_contact_frames(stats, output_dir / "aggregate_contact_frames.png")
    plot_demo_region_heatmap(aggregate, output_dir / "aggregate_demo_heatmap.png")
    with (output_dir / "aggregate_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    write_markdown_report(aggregate, stats, output_dir)
    return stats


def plot_selection(
    demo: DemoData,
    tracks_px: np.ndarray,
    contact_frame: int,
    selected: Dict[str, List[int]],
    baseline_idx: np.ndarray,
    out_path: Path,
) -> None:
    colors = {
        "executor": "#1f77b4",
        "object": "#ff7f0e",
        "contact": "#d62728",
        "background": "#2ca02c",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    ax = axes[0, 0]
    ax.imshow(demo.first_frame)
    ax.set_title("First Frame: Weak Region Selection")
    for region, idxs in selected.items():
        pts = tracks_px[0, np.asarray(idxs, dtype=np.int64)]
        ax.scatter(pts[:, 0], pts[:, 1], s=35, c=colors[region], label=region, edgecolors="white", linewidths=0.6)
    ax.legend(loc="upper right")
    ax.set_axis_off()

    ax = axes[0, 1]
    ax.imshow(demo.images[min(contact_frame, demo.images.shape[0] - 1)])
    ax.set_title(f"Contact Frame {contact_frame}: Weak Region Selection")
    for region, idxs in selected.items():
        pts = tracks_px[min(contact_frame, tracks_px.shape[0] - 1), np.asarray(idxs, dtype=np.int64)]
        ax.scatter(pts[:, 0], pts[:, 1], s=35, c=colors[region], label=region, edgecolors="white", linewidths=0.6)
    ax.set_axis_off()

    ax = axes[1, 0]
    ax.imshow(demo.first_frame)
    pts = tracks_px[0, baseline_idx]
    ax.scatter(pts[:, 0], pts[:, 1], s=30, c="#9467bd", edgecolors="white", linewidths=0.6)
    ax.set_title("First Frame: Baseline Grid Selection")
    ax.set_axis_off()

    ax = axes[1, 1]
    ax.imshow(demo.images[min(contact_frame, demo.images.shape[0] - 1)])
    for region, idxs in selected.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        traj = tracks_px[:, idx_arr]
        for point_idx in range(traj.shape[1]):
            ax.plot(traj[:, point_idx, 0], traj[:, point_idx, 1], color=colors[region], alpha=0.35, linewidth=1.0)
    ax.set_title("Selected Track Trajectories")
    ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def iter_demo_keys(file_path: Path, max_demos: int | None) -> Iterable[str]:
    with h5py.File(file_path, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=lambda name: int(name.split("_")[-1]))
    if max_demos is not None:
        demo_keys = demo_keys[:max_demos]
    return demo_keys


def analyze_demo(
    file_path: Path,
    demo_key: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    demo = load_demo(file_path=file_path, demo_key=demo_key, track_key=args.track_key, image_key=args.image_key)
    tracks_px = ensure_pixel_tracks(demo.tracks, width=demo.image_width, height=demo.image_height)
    contact_frame, diagnostics = estimate_contact_frame(
        tracks_px=tracks_px,
        ee_pos=demo.ee_pos,
        gripper_states=demo.gripper_states,
    )
    features = compute_track_features(
        tracks_px=tracks_px,
        ee_pos=demo.ee_pos,
        gripper_states=demo.gripper_states,
        contact_frame=contact_frame,
        contact_window=args.contact_window,
    )
    scores = score_tracks(features)
    selected = select_region_tracks(
        tracks_px=tracks_px,
        scores=scores,
        contact_frame=contact_frame,
        counts={
            "executor": args.executor_count,
            "object": args.object_count,
            "contact": args.contact_count,
            "background": args.background_count,
        },
        min_dist=args.min_dist_px,
    )
    baseline_idx = baseline_grid_selection(tracks_px=tracks_px, num_points=args.num_select)

    summary = summarize_selection(
        selected=selected,
        scores=scores,
        features=features,
        baseline_idx=baseline_idx,
    )
    summary.update(
        {
            "file_path": str(file_path),
            "demo_key": demo_key,
            "contact_frame": int(contact_frame),
            "num_tracks": int(tracks_px.shape[1]),
            "diagnostics": diagnostics,
        }
    )

    demo_out_dir = args.output_dir / file_path.stem / demo_key
    demo_out_dir.mkdir(parents=True, exist_ok=True)
    plot_selection(
        demo=demo,
        tracks_px=tracks_px,
        contact_frame=contact_frame,
        selected=selected,
        baseline_idx=baseline_idx,
        out_path=demo_out_dir / "selection_overlay.png",
    )
    with (demo_out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze CoTracker point selection with weak region heuristics.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("/home/robot/QueST/data/libero/libero_object"),
        help="Path to a single HDF5 demo file or a directory containing *_demo.hdf5 files.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*_demo.hdf5",
        help="Glob pattern when --input-path is a directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/robot/QueST/experiments/track_region_analysis"),
        help="Directory for JSON summaries and overlay figures.",
    )
    parser.add_argument("--track-key", type=str, default="agentview", help="Key inside demo/tracks.")
    parser.add_argument("--image-key", type=str, default="agentview_rgb", help="Observation image key for overlays.")
    parser.add_argument("--max-files", type=int, default=1, help="Limit the number of HDF5 files.")
    parser.add_argument("--max-demos", type=int, default=3, help="Limit the number of demos per file.")
    parser.add_argument("--contact-window", type=int, default=8, help="Frames around estimated contact for scoring.")
    parser.add_argument("--num-select", type=int, default=32, help="Baseline number of selected tracks.")
    parser.add_argument("--executor-count", type=int, default=10, help="Weak-supervised executor quota.")
    parser.add_argument("--object-count", type=int, default=12, help="Weak-supervised object quota.")
    parser.add_argument("--contact-count", type=int, default=6, help="Weak-supervised contact quota.")
    parser.add_argument("--background-count", type=int, default=4, help="Weak-supervised background quota.")
    parser.add_argument("--min-dist-px", type=float, default=8.0, help="Greedy diversity distance in pixels.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    input_path = args.input_path.expanduser()
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.rglob(args.pattern))
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No HDF5 files found under {input_path}")

    aggregate: List[Dict[str, object]] = []
    for file_path in files:
        for demo_key in iter_demo_keys(file_path, args.max_demos):
            summary = analyze_demo(file_path=file_path, demo_key=demo_key, args=args)
            aggregate.append(summary)

    with (args.output_dir / "aggregate_summary.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)
    generate_batch_report(aggregate, args.output_dir)
    print(f"[info] analyzed {len(aggregate)} demos into {args.output_dir}")


if __name__ == "__main__":
    main()
