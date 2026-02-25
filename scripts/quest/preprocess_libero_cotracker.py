#!/usr/bin/env python3
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm


def sample_double_grid(n: int, device: torch.device) -> torch.Tensor:
    grid1 = torch.linspace(0.05, 0.85, n, device=device)
    grid2 = torch.linspace(0.15, 0.95, n, device=device)
    u1, v1 = torch.meshgrid(grid1, grid1, indexing="ij")
    u2, v2 = torch.meshgrid(grid2, grid2, indexing="ij")
    pts1 = torch.stack([u1.reshape(-1), v1.reshape(-1)], dim=-1)
    pts2 = torch.stack([u2.reshape(-1), v2.reshape(-1)], dim=-1)
    return torch.cat([pts1, pts2], dim=0)


def build_queries(
    t: int,
    h: int,
    w: int,
    num_random_points: int,
    grid_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    random_xy = torch.stack(
        [
            torch.randint(0, w, (num_random_points,), device=device),
            torch.randint(0, h, (num_random_points,), device=device),
        ],
        dim=-1,
    ).float()
    random_t = torch.randint(0, t, (num_random_points, 1), device=device).float()
    random_queries = torch.cat([random_t, random_xy], dim=-1).unsqueeze(0)  # (1, N, 3), (t, x, y)

    grid_xy = sample_double_grid(grid_size, device=device)
    grid_xy[:, 0] = grid_xy[:, 0] * w
    grid_xy[:, 1] = grid_xy[:, 1] * h
    grid_t = torch.randint(0, t, (grid_xy.shape[0], 1), device=device).float()
    grid_queries = torch.cat([grid_t, grid_xy], dim=-1).unsqueeze(0)  # (1, N, 3), (t, x, y)
    return random_queries, grid_queries


def track_and_refine(
    tracker,
    video: torch.Tensor,
    queries: torch.Tensor,
    var_threshold: float,
    width: int,
    height: int,
):
    pred_tracks, pred_vis = tracker(video, queries=queries, backward_tracking=True)
    var = torch.var(pred_tracks, dim=1).sum(dim=-1)[0]  # (N,)
    keep_idx = torch.where(var > var_threshold)[0]

    if keep_idx.numel() == 0:
        keep_idx = torch.arange(var.shape[0], device=var.device)

    refined_queries = queries[:, keep_idx].clone()
    if refined_queries.shape[1] < queries.shape[1]:
        repeat = int(np.ceil(queries.shape[1] / refined_queries.shape[1]))
        refined_queries = torch.tile(refined_queries, (1, repeat, 1))[:, : queries.shape[1]]

    noise_scale = 0.05 * max(width, height)
    refined_queries[:, :, 1:] += torch.randn_like(refined_queries[:, :, 1:]) * noise_scale
    refined_queries[:, :, 1].clamp_(0, width - 1)
    refined_queries[:, :, 2].clamp_(0, height - 1)

    pred_tracks, pred_vis = tracker(video, queries=refined_queries, backward_tracking=True)
    return pred_tracks, pred_vis


@torch.no_grad()
def extract_tracks_for_video(
    tracker,
    video_hwc: np.ndarray,
    device: torch.device,
    num_random_points: int,
    grid_size: int,
    var_threshold_random: float,
    var_threshold_grid: float,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if video_hwc.ndim != 4 or video_hwc.shape[-1] != 3:
        raise ValueError(f"Expected video with shape (T, H, W, 3), got {video_hwc.shape}")

    t, h, w, _ = video_hwc.shape
    video = torch.from_numpy(video_hwc).to(device=device, dtype=torch.float32)
    video = video.permute(0, 3, 1, 2).unsqueeze(0)  # (1, T, 3, H, W)

    random_queries, grid_queries = build_queries(
        t=t,
        h=h,
        w=w,
        num_random_points=num_random_points,
        grid_size=grid_size,
        device=device,
    )

    random_tracks, random_vis = track_and_refine(
        tracker=tracker,
        video=video,
        queries=random_queries,
        var_threshold=var_threshold_random,
        width=w,
        height=h,
    )
    grid_tracks, grid_vis = track_and_refine(
        tracker=tracker,
        video=video,
        queries=grid_queries,
        var_threshold=var_threshold_grid,
        width=w,
        height=h,
    )

    tracks = torch.cat([grid_tracks, random_tracks], dim=2)[0]  # (T, N, 2)
    vis = torch.cat([grid_vis, random_vis], dim=2)[0]  # (T, N)

    if normalize:
        tracks[:, :, 0] = tracks[:, :, 0] / max(float(w), 1.0)
        tracks[:, :, 1] = tracks[:, :, 1] / max(float(h), 1.0)
        tracks = torch.clamp(tracks, 0.0, 1.0)

    return tracks.cpu().numpy().astype(np.float32), vis.cpu().numpy().astype(np.float32)


def get_hdf5_files(input_path: Path, pattern: str) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.rglob(pattern))


def default_track_key(obs_key: str) -> str:
    if obs_key.endswith("_rgb"):
        return obs_key[: -len("_rgb")]
    return obs_key


def process_hdf5_file(file_path: Path, tracker, args, device: torch.device):
    with h5py.File(file_path, "r+") as f:
        if "data" not in f:
            print(f"[skip] missing 'data' group: {file_path}")
            return

        def demo_sort_key(name: str):
            suffix = name.split("_")[-1]
            return (0, int(suffix)) if suffix.isdigit() else (1, name)

        demos = sorted(f["data"].keys(), key=demo_sort_key)
        if args.max_demos is not None:
            demos = demos[: args.max_demos]

        for demo_key in tqdm(demos, desc=f"{file_path.name}", leave=False):
            demo = f["data"][demo_key]
            if "obs" not in demo:
                continue
            obs_group = demo["obs"]
            tracks_group = demo.require_group(args.tracks_group)
            vis_group = demo.require_group(args.vis_group) if args.save_vis else None

            for obs_key in args.obs_keys:
                if obs_key not in obs_group:
                    continue
                track_key = default_track_key(obs_key)
                if (not args.overwrite) and (track_key in tracks_group):
                    continue

                video = obs_group[obs_key][()]
                extracted = False
                for attempt in range(args.retry_on_oom + 1):
                    try:
                        tracks, vis = extract_tracks_for_video(
                            tracker=tracker,
                            video_hwc=video,
                            device=device,
                            num_random_points=args.num_random_points,
                            grid_size=args.grid_size,
                            var_threshold_random=args.var_threshold_random,
                            var_threshold_grid=args.var_threshold_grid,
                            normalize=args.normalize,
                        )
                        extracted = True
                        break
                    except torch.cuda.OutOfMemoryError:
                        if device.type == "cuda" and attempt < args.retry_on_oom:
                            print(
                                f"[warn] OOM on {file_path.name}/{demo_key}/{obs_key}, "
                                f"retry {attempt + 1}/{args.retry_on_oom} after empty_cache."
                            )
                            torch.cuda.empty_cache()
                            continue
                        raise
                if not extracted:
                    raise RuntimeError(
                        f"Failed to extract tracks for {file_path.name}/{demo_key}/{obs_key}."
                    )

                if track_key in tracks_group:
                    del tracks_group[track_key]
                tracks_group.create_dataset(
                    track_key,
                    data=tracks,
                    compression="gzip",
                    compression_opts=4,
                )

                if args.save_vis:
                    if track_key in vis_group:
                        del vis_group[track_key]
                    vis_group.create_dataset(
                        track_key,
                        data=vis,
                        compression="gzip",
                        compression_opts=4,
                    )
            if device.type == "cuda" and args.empty_cache_every_demo:
                torch.cuda.empty_cache()
            f.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Extract CoTracker tracks for LIBERO demos and store them into each HDF5 file."
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default="data/libero/libero_object",
        help="Path to a LIBERO suite folder or a single *_demo.hdf5 file.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*_demo.hdf5",
        help="Glob pattern used when --input-path is a directory.",
    )
    parser.add_argument(
        "--obs-keys",
        nargs="+",
        default=["agentview_rgb", "eye_in_hand_rgb"],
        help="Observation RGB keys used to extract tracks.",
    )
    parser.add_argument(
        "--tracks-group",
        type=str,
        default="tracks",
        help="Group name under each demo to store tracks.",
    )
    parser.add_argument(
        "--vis-group",
        type=str,
        default="tracks_vis",
        help="Group name under each demo to store visibility masks.",
    )
    parser.add_argument("--save-vis", action="store_true", help="Save CoTracker visibility masks.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing tracks.")
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize coordinates to [0,1] before saving.",
    )
    parser.add_argument(
        "--num-random-points",
        type=int,
        default=1000,
        help="Number of random query points for CoTracker.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=7,
        help="Grid size for double-grid query points (2 * n * n points).",
    )
    parser.add_argument(
        "--var-threshold-random",
        type=float,
        default=10.0,
        help="Variance threshold for random points refinement.",
    )
    parser.add_argument(
        "--var-threshold-grid",
        type=float,
        default=0.0,
        help="Variance threshold for grid points refinement.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for CoTracker inference.",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of HDF5 files.")
    parser.add_argument("--max-demos", type=int, default=None, help="Limit number of demos per HDF5 file.")
    parser.add_argument(
        "--tracker-name",
        type=str,
        default="cotracker2",
        help="Torch hub model name from facebookresearch/co-tracker.",
    )
    parser.add_argument(
        "--retry-on-oom",
        type=int,
        default=2,
        help="Retries per demo on CUDA OOM with empty_cache, keeping the same tracking parameters.",
    )
    parser.add_argument(
        "--empty-cache-every-demo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Call torch.cuda.empty_cache() after each demo when using CUDA.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    input_path = Path(args.input_path).expanduser()
    hdf5_files = get_hdf5_files(input_path, args.pattern)
    if args.max_files is not None:
        hdf5_files = hdf5_files[: args.max_files]
    if len(hdf5_files) == 0:
        raise FileNotFoundError(f"No HDF5 files found under: {input_path}")

    print(f"[info] loading tracker: {args.tracker_name} on {device}")
    tracker = torch.hub.load("facebookresearch/co-tracker", args.tracker_name)
    tracker = tracker.eval().to(device)

    for file_path in tqdm(hdf5_files, desc="files"):
        process_hdf5_file(file_path, tracker, args, device)

    print("[info] done")


if __name__ == "__main__":
    main()
