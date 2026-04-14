#!/usr/bin/env python3
"""
Validate a minimal trajectory-depth fusion scheme on one LIBERO task/demo.

Fusion logic:
1. Replay GT depth from simulator states.
2. Sample depth at each stored CoTracker point.
3. Treat each point as pseudo-3D (x, y, z_norm).
4. Compute 2D motion and 3D motion.
5. Use gate = motion3d / (motion2d + eps) to build a depth-modulated trajectory tensor.

Outputs:
- HDF5 file with depth and fused trajectory features
- Summary JSON
- Validation figure with curves and overlays
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
from robosuite.utils.camera_utils import get_real_depth_map

ROOT = Path("/home/robot/QueST")
AMPLIFY_ROOT = Path("/home/robot/桌面/AMPLIFY")
if str(AMPLIFY_ROOT) not in sys.path:
    sys.path.append(str(AMPLIFY_ROOT))

from LIBERO.libero.libero import benchmark as libero_benchmark  # type: ignore
from LIBERO.libero.libero.envs import OffScreenRenderEnv  # type: ignore
from amplify.utils.libero_utils.wrappers import EnvStateWrapper, LiberoImageUpsideDownWrapper, LiberoObservationWrapper  # type: ignore


def ensure_pixel_tracks(tracks: np.ndarray, width: int, height: int) -> np.ndarray:
    tracks = np.asarray(tracks, dtype=np.float32)
    xy = tracks[..., :2].copy()
    if np.nanmax(np.abs(xy)) <= 1.5:
        xy[..., 0] *= float(width - 1)
        xy[..., 1] *= float(height - 1)
    return xy


def normalize_tracks01(tracks_px: np.ndarray, width: int, height: int) -> np.ndarray:
    tracks = tracks_px.astype(np.float32).copy()
    tracks[..., 0] /= max(float(width - 1), 1.0)
    tracks[..., 1] /= max(float(height - 1), 1.0)
    return np.clip(tracks, 0.0, 1.0)


def sample_track_depth(depth_video: np.ndarray, tracks_px: np.ndarray) -> np.ndarray:
    t, h, w = depth_video.shape
    xy = ensure_pixel_tracks(tracks_px, width=w, height=h)
    x = np.clip(xy[..., 0], 0, w - 1)
    y = np.clip(xy[..., 1], 0, h - 1)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    wa = (x1 - x) * (y1 - y)
    wb = (x - x0) * (y1 - y)
    wc = (x1 - x) * (y - y0)
    wd = (x - x0) * (y - y0)

    sampled = np.empty((t, tracks_px.shape[1]), dtype=np.float32)
    for i in range(t):
        d = depth_video[i]
        sampled[i] = (
            wa[i] * d[y0[i], x0[i]]
            + wb[i] * d[y0[i], x1[i]]
            + wc[i] * d[y1[i], x0[i]]
            + wd[i] * d[y1[i], x1[i]]
        )
    return sampled


def build_track_depth_fusion(tracks_px: np.ndarray, sampled_depth: np.ndarray, width: int, height: int) -> Dict[str, np.ndarray]:
    eps = 1e-6
    tracks01 = normalize_tracks01(tracks_px, width=width, height=height)

    depth_lo = np.percentile(sampled_depth, 5)
    depth_hi = np.percentile(sampled_depth, 95)
    if depth_hi - depth_lo < eps:
        depth_norm = np.zeros_like(sampled_depth, dtype=np.float32)
    else:
        depth_norm = np.clip((sampled_depth - depth_lo) / (depth_hi - depth_lo), 0.0, 1.0).astype(np.float32)

    dxy = np.zeros_like(tracks01, dtype=np.float32)
    dxy[1:] = tracks01[1:] - tracks01[:-1]
    dz = np.zeros_like(depth_norm, dtype=np.float32)
    dz[1:] = depth_norm[1:] - depth_norm[:-1]

    motion2d = np.linalg.norm(dxy, axis=-1)
    motion3d = np.sqrt(motion2d ** 2 + dz ** 2)
    gate = np.clip(motion3d / (motion2d + eps), 1.0, 3.0).astype(np.float32)

    dx_mod = dxy[..., 0] * gate
    dy_mod = dxy[..., 1] * gate
    fused = np.stack(
        [tracks01[..., 0], tracks01[..., 1], depth_norm, dx_mod, dy_mod, dz, gate],
        axis=-1,
    ).astype(np.float32)

    return {
        "tracks_xy01": tracks01,
        "depth_tracks": sampled_depth.astype(np.float32),
        "depth_norm": depth_norm,
        "dxy": dxy,
        "dz": dz,
        "motion2d": motion2d.astype(np.float32),
        "motion3d": motion3d.astype(np.float32),
        "gate": gate,
        "fused": fused,
    }


def build_env(task_suite: str, task_name: str, img_size: int):
    bench = libero_benchmark.get_benchmark_dict()[task_suite]()
    task_idx = None
    task = None
    for i in range(bench.get_num_tasks()):
        cand = bench.get_task(i)
        if cand.name == task_name:
            task_idx = i
            task = cand
            break
    if task_idx is None or task is None:
        raise ValueError(f"Task {task_name} not found in suite {task_suite}")

    env_args = {
        "bddl_file_name": os.path.join(
            str(AMPLIFY_ROOT / "LIBERO" / "libero" / "libero"),
            "bddl_files",
            task.problem_folder,
            task.bddl_file,
        ),
        "camera_heights": img_size,
        "camera_widths": img_size,
        "ignore_done": True,
        "camera_depths": True,
        "camera_names": ["agentview", "robot0_eye_in_hand"],
    }
    env = OffScreenRenderEnv(**env_args)
    env = EnvStateWrapper(env)
    env = LiberoImageUpsideDownWrapper(env)
    env = LiberoObservationWrapper(env, masks=None, cameras=env_args["camera_names"])
    return env


def get_env_sim(env):
    cur = env
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "sim"):
            return cur.sim
        cur = getattr(cur, "env", None)
    raise RuntimeError("Failed to locate underlying sim for depth conversion")


def replay_gt_depth(task_suite: str, task_name: str, states: np.ndarray, img_size: int) -> np.ndarray:
    env = build_env(task_suite=task_suite, task_name=task_name, img_size=img_size)
    try:
        env.reset()
        sim = get_env_sim(env)
        depth = np.empty((states.shape[0], img_size, img_size), dtype=np.float32)
        for t, state in enumerate(states):
            obs = env.regenerate_obs_from_state(state)
            depth[t] = get_real_depth_map(sim, np.asarray(obs["depth"][0], dtype=np.float32))
        return depth
    finally:
        try:
            env.close()
        except Exception:
            pass


def detect_peak_frames(signal: np.ndarray) -> Tuple[int, int]:
    t = signal.shape[0]
    early = int(np.argmax(signal[: max(1, t // 2)]))
    late = int(np.argmax(signal[max(1, t // 2):]) + max(1, t // 2))
    return early, late


def top_tracks_for_frame(metric: np.ndarray, frame: int, count: int) -> np.ndarray:
    lo = max(0, frame - 3)
    hi = min(metric.shape[0], frame + 4)
    score = metric[lo:hi].mean(axis=0)
    return np.argsort(score)[-count:][::-1].astype(np.int64)


def plot_validation(
    first_frame: np.ndarray,
    mid_frame: np.ndarray,
    tracks_px: np.ndarray,
    fusion: Dict[str, np.ndarray],
    early_peak: int,
    late_peak: int,
    out_path: Path,
) -> Dict[str, np.ndarray]:
    motion2d = fusion["motion2d"]
    motion3d = fusion["motion3d"]
    gate = fusion["gate"]

    global_motion2d = np.median(motion2d, axis=1)
    global_motion3d = np.median(motion3d, axis=1)
    global_gate = np.median(gate, axis=1)
    global_depth = np.median(np.abs(fusion["dz"]), axis=1)

    top_early_2d = top_tracks_for_frame(motion2d, early_peak, count=16)
    top_early_3d = top_tracks_for_frame(motion3d, early_peak, count=16)
    top_late_3d = top_tracks_for_frame(motion3d, late_peak, count=16)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    ax = axes[0, 0]
    ax.plot(global_motion2d, label="median 2D motion", color="#1f77b4")
    ax.plot(global_depth, label="median |dz|", color="#ff7f0e")
    ax.plot(global_motion3d, label="median 3D motion", color="#d62728")
    ax.axvline(early_peak, color="black", linestyle="--", alpha=0.6)
    ax.axvline(late_peak, color="black", linestyle="--", alpha=0.6)
    ax.set_title("Global Motion Signals")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.plot(global_gate, color="#2ca02c")
    ax.axvline(early_peak, color="black", linestyle="--", alpha=0.6)
    ax.axvline(late_peak, color="black", linestyle="--", alpha=0.6)
    ax.set_title("Median Depth Gate")
    ax.grid(alpha=0.2)

    ax = axes[0, 2]
    ax.imshow(first_frame)
    pts = tracks_px[0, top_early_2d]
    ax.scatter(pts[:, 0], pts[:, 1], s=28, c="#1f77b4", edgecolors="white", linewidths=0.5)
    ax.set_title("First Frame: Top Early 2D-Motion Tracks")
    ax.set_axis_off()

    ax = axes[1, 0]
    ax.imshow(first_frame)
    pts = tracks_px[0, top_early_3d]
    ax.scatter(pts[:, 0], pts[:, 1], s=28, c="#d62728", edgecolors="white", linewidths=0.5)
    ax.set_title("First Frame: Top Early Fused Tracks")
    ax.set_axis_off()

    ax = axes[1, 1]
    ax.imshow(mid_frame)
    pts = tracks_px[late_peak, top_late_3d]
    ax.scatter(pts[:, 0], pts[:, 1], s=28, c="#9467bd", edgecolors="white", linewidths=0.5)
    ax.set_title("Late Peak Frame: Top Late Fused Tracks")
    ax.set_axis_off()

    ax = axes[1, 2]
    ax.imshow(mid_frame)
    for idx in top_late_3d[:8]:
        traj = tracks_px[:, idx]
        ax.plot(traj[:, 0], traj[:, 1], linewidth=1.1, alpha=0.55)
    ax.set_title("Late Fused Track Trajectories")
    ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "global_motion2d": global_motion2d,
        "global_motion3d": global_motion3d,
        "global_gate": global_gate,
        "global_depth": global_depth,
        "top_early_2d": top_early_2d,
        "top_early_3d": top_early_3d,
        "top_late_3d": top_late_3d,
    }


def plot_depth_track_overlay(
    first_rgb: np.ndarray,
    early_rgb: np.ndarray,
    late_rgb: np.ndarray,
    first_depth: np.ndarray,
    early_depth: np.ndarray,
    late_depth: np.ndarray,
    tracks_px: np.ndarray,
    fusion: Dict[str, np.ndarray],
    early_peak: int,
    late_peak: int,
    out_path: Path,
) -> None:
    motion2d = fusion["motion2d"]
    motion3d = fusion["motion3d"]
    gate = fusion["gate"]
    top_early_2d = top_tracks_for_frame(motion2d, early_peak, count=16)
    top_early_3d = top_tracks_for_frame(motion3d, early_peak, count=16)
    top_late_3d = top_tracks_for_frame(motion3d, late_peak, count=16)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    ax = axes[0, 0]
    ax.imshow(first_rgb)
    pts = tracks_px[0, top_early_2d]
    ax.scatter(pts[:, 0], pts[:, 1], s=26, c="#1f77b4", edgecolors="white", linewidths=0.4)
    ax.set_title("RGB First Frame: Top Early 2D Tracks")
    ax.set_axis_off()

    ax = axes[0, 1]
    im = ax.imshow(first_depth, cmap="viridis")
    pts = tracks_px[0, top_early_2d]
    ax.scatter(pts[:, 0], pts[:, 1], s=22, c="#ffcc00", edgecolors="black", linewidths=0.35)
    ax.set_title("Depth First Frame + Top Early 2D Tracks")
    ax.set_axis_off()
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[0, 2]
    im = ax.imshow(early_depth, cmap="viridis")
    pts = tracks_px[early_peak, top_early_3d]
    gate_vals = gate[early_peak, top_early_3d]
    sc = ax.scatter(pts[:, 0], pts[:, 1], s=28, c=gate_vals, cmap="magma", edgecolors="white", linewidths=0.4)
    ax.set_title(f"Depth Early Peak {early_peak} + Fused Tracks")
    ax.set_axis_off()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label="Depth Gate")

    ax = axes[1, 0]
    ax.imshow(early_rgb)
    idxs = top_early_3d[:8]
    for idx in idxs:
        traj = tracks_px[: early_peak + 1, idx]
        ax.plot(traj[:, 0], traj[:, 1], linewidth=1.1, alpha=0.6)
    ax.set_title("RGB Early Window: Fused Trajectories")
    ax.set_axis_off()

    ax = axes[1, 1]
    im = ax.imshow(late_depth, cmap="viridis")
    pts = tracks_px[late_peak, top_late_3d]
    gate_vals = gate[late_peak, top_late_3d]
    sc = ax.scatter(pts[:, 0], pts[:, 1], s=28, c=gate_vals, cmap="magma", edgecolors="white", linewidths=0.4)
    ax.set_title(f"Depth Late Peak {late_peak} + Fused Tracks")
    ax.set_axis_off()
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label="Depth Gate")

    ax = axes[1, 2]
    ax.imshow(late_rgb)
    idxs = top_late_3d[:8]
    for idx in idxs:
        traj = tracks_px[:, idx]
        ax.plot(traj[:, 0], traj[:, 1], linewidth=1.1, alpha=0.6)
    ax.set_title("RGB Late Window: Fused Trajectories")
    ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def write_hdf5(out_path: Path, tracks_px: np.ndarray, depth_video: np.ndarray, fusion: Dict[str, np.ndarray]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        root = f.create_group("root")
        view = root.create_group("agentview")
        view.create_dataset("tracks_px", data=tracks_px.astype(np.float32), dtype="float32")
        view.create_dataset("depth", data=depth_video.astype(np.float32), dtype="float32")
        view.create_dataset("track_depth", data=fusion["depth_tracks"], dtype="float32")
        view.create_dataset("track_depth_norm", data=fusion["depth_norm"], dtype="float32")
        view.create_dataset("track_depth_gate", data=fusion["gate"], dtype="float32")
        view.create_dataset("track_depth_fused", data=fusion["fused"], dtype="float32")


def write_back_to_task_file(task_file: Path, demo_key: str, dataset_key: str, fused: np.ndarray) -> None:
    parts = [part for part in dataset_key.split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"dataset_key must be nested like tracks_fused/agentview, got {dataset_key}")

    with h5py.File(task_file, "a") as f:
        node = f["data"][demo_key]
        for part in parts[:-1]:
            node = node.require_group(part)
        leaf = parts[-1]
        if leaf in node:
            del node[leaf]
        node.create_dataset(leaf, data=fused.astype(np.float32), dtype="float32")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate track-depth fusion and optionally write it back to task HDF5.")
    parser.add_argument(
        "--task-file",
        type=Path,
        default=ROOT / "data/libero/libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket_demo.hdf5",
    )
    parser.add_argument("--demo-key", type=str, default="demo_0")
    parser.add_argument("--task-suite", type=str, default="libero_object")
    parser.add_argument("--view", type=str, default="agentview")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--write-back", action="store_true")
    parser.add_argument("--write-key", type=str, default="tracks_fused/agentview")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_file = args.task_file
    demo_key = args.demo_key
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = ROOT / "experiments/track_depth_fusion_validation" / f"{task_file.stem}_{demo_key}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(task_file, "r") as f:
        demo = f["data"][demo_key]
        task_name = task_file.stem.replace("_demo", "")
        tracks = np.asarray(demo["tracks"][args.view], dtype=np.float32)
        rgb_video = np.asarray(demo["obs"][f"{args.view}_rgb"], dtype=np.uint8)
        first_frame = rgb_video[0]
        states = np.asarray(demo["states"], dtype=np.float32)

    img_size = int(first_frame.shape[0])
    depth_video = replay_gt_depth(task_suite=args.task_suite, task_name=task_name, states=states, img_size=img_size)
    tracks_px = ensure_pixel_tracks(tracks, width=img_size, height=img_size)
    depth_tracks = sample_track_depth(depth_video, tracks_px)
    fusion = build_track_depth_fusion(tracks_px, depth_tracks, width=img_size, height=img_size)

    global_signal = np.median(fusion["motion3d"], axis=1)
    early_peak, late_peak = detect_peak_frames(global_signal)
    plot_info = plot_validation(
        first_frame=first_frame,
        mid_frame=rgb_video[late_peak],
        tracks_px=tracks_px,
        fusion=fusion,
        early_peak=early_peak,
        late_peak=late_peak,
        out_path=out_dir / "track_depth_validation.png",
    )

    plot_depth_track_overlay(
        first_rgb=rgb_video[0],
        early_rgb=rgb_video[early_peak],
        late_rgb=rgb_video[late_peak],
        first_depth=depth_video[0],
        early_depth=depth_video[early_peak],
        late_depth=depth_video[late_peak],
        tracks_px=tracks_px,
        fusion=fusion,
        early_peak=early_peak,
        late_peak=late_peak,
        out_path=out_dir / "track_depth_overlay.png",
    )

    write_hdf5(out_dir / "track_depth_fused.hdf5", tracks_px, depth_video, fusion)
    if args.write_back:
        write_back_to_task_file(task_file, demo_key, args.write_key, fusion["fused"])

    summary = {
        "task_file": str(task_file),
        "demo_key": demo_key,
        "view": args.view,
        "num_frames": int(tracks_px.shape[0]),
        "num_tracks": int(tracks_px.shape[1]),
        "early_peak": int(early_peak),
        "late_peak": int(late_peak),
        "median_gate_mean": float(np.median(fusion["gate"])),
        "median_motion2d_mean": float(np.median(fusion["motion2d"])),
        "median_motion3d_mean": float(np.median(fusion["motion3d"])),
        "write_back": bool(args.write_back),
        "write_key": args.write_key if args.write_back else None,
        "top_early_2d": plot_info["top_early_2d"].astype(int).tolist(),
        "top_early_3d": plot_info["top_early_3d"].astype(int).tolist(),
        "top_late_3d": plot_info["top_late_3d"].astype(int).tolist(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
