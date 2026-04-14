import argparse
import copy
import inspect
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader

import quest.utils.utils as utils


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _strip_traj_from_policy_cfg(policy_cfg) -> None:
    with open_dict(policy_cfg):
        for key in [
            "traj_encoder",
            "traj_predictor",
            "traj_loss",
            "traj_noise_std",
            "traj_loss_scale",
            "traj_pred_in_train_prob",
        ]:
            if key in policy_cfg:
                del policy_cfg[key]


def load_model(checkpoint: Path, device: str):
    state_dict = torch.load(checkpoint, map_location="cpu")
    cfg = OmegaConf.create(state_dict["config"])
    _strip_traj_from_policy_cfg(cfg.algo.policy)
    model = instantiate(cfg["algo"]["policy"], shape_meta=cfg["task"]["shape_meta"])
    load_result = model.load_state_dict(state_dict["model"], strict=False)
    model.to(device)
    if hasattr(model, "device"):
        model.device = device
    if hasattr(model, "policy_prior") and hasattr(model.policy_prior, "device"):
        model.policy_prior.device = device
    model.eval()
    return model, cfg, load_result


def build_dataset_from_cfg(task_cfg):
    dataset_cfg = copy.deepcopy(task_cfg["dataset"])
    target = dataset_cfg.get("_target_", None)
    if target == "quest.utils.libero_utils.build_dataset":
        from quest.utils.libero_utils import build_dataset

        valid_keys = set(inspect.signature(build_dataset).parameters.keys())
        with open_dict(dataset_cfg):
            for key in list(dataset_cfg.keys()):
                if key == "_target_":
                    continue
                if key not in valid_keys:
                    del dataset_cfg[key]
    return instantiate(dataset_cfg)


def collect_batches(dataset, batch_size: int, num_batches: int):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    batches = []
    for idx, batch in enumerate(loader):
        batches.append(batch)
        if idx + 1 >= num_batches:
            break
    return batches


def configure_variant(model, variant: str, args) -> None:
    prior = model.policy_prior
    if hasattr(prior, "configure_sampling"):
        prior.configure_sampling(sampling_mode="topk", top_p=args.top_p)
    if variant == "hard":
        if hasattr(prior, "disable_adaptive_decoding"):
            prior.disable_adaptive_decoding()
        return
    prior.configure_adaptive_decoding(
        enabled=True,
        entropy_threshold=args.entropy_threshold,
        soft_top_n=args.soft_top_n,
        soft_top_p=args.soft_top_p,
        candidate_strategy=args.candidate_strategy,
        levelwise_feedback_mode="packed",
        hybrid_alpha=0.5,
        anchor_scale=0.0,
        persistence_window=0,
        delayed_commitment=False,
        boundary_only=True,
        trigger_only=False,
    )


def _to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def evaluate_variant(model, batches, device: str):
    metrics = {
        "front_horizon_mae": [],
        "full_chunk_mae": [],
        "entropy": [],
        "top1_prob": [],
        "top1_margin": [],
        "soft_feedback": [],
        "sampled_indices": [],
    }
    for batch in batches:
        batch_device = utils.map_tensor_to_device(copy.deepcopy(batch), device)
        with torch.no_grad():
            pred_actions = model.sample_actions(batch_device)
        pred_actions = torch.from_numpy(pred_actions).to(device).permute(1, 0, 2)
        gt_actions = batch_device["actions"][:, : pred_actions.shape[1], :]
        horizon = min(model.action_horizon, pred_actions.shape[1], gt_actions.shape[1])
        metrics["front_horizon_mae"].append(
            torch.abs(pred_actions[:, :horizon] - gt_actions[:, :horizon]).mean().item()
        )
        metrics["full_chunk_mae"].append(torch.abs(pred_actions - gt_actions).mean().item())

        diag = model.pop_last_generation_diagnostics()
        if diag is None:
            continue
        for key in ["entropy", "top1_prob", "top1_margin", "soft_feedback", "sampled_indices"]:
            if key in diag:
                metrics[key].append(_to_numpy(diag[key]))

    out = {
        "front_horizon_mae_mean": float(np.mean(metrics["front_horizon_mae"])),
        "front_horizon_mae_std": float(np.std(metrics["front_horizon_mae"])),
        "full_chunk_mae_mean": float(np.mean(metrics["full_chunk_mae"])),
        "full_chunk_mae_std": float(np.std(metrics["full_chunk_mae"])),
    }

    for key in ["entropy", "top1_prob", "top1_margin", "soft_feedback", "sampled_indices"]:
        if metrics[key]:
            out[key] = np.concatenate(metrics[key], axis=0)
    return out


def save_line_plot(results, output_dir: Path):
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    specs = [
        ("entropy", "Mean Entropy"),
        ("top1_prob", "Mean Top-1 Prob"),
        ("top1_margin", "Mean Top-1 Margin"),
    ]
    for ax, (key, title) in zip(axes, specs):
        for name, payload in results.items():
            if key not in payload:
                continue
            mean_curve = payload[key].mean(axis=0)
            ax.plot(np.arange(mean_curve.shape[0]), mean_curve, marker="o", label=name)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Generation Step")
    fig.tight_layout()
    fig.savefig(output_dir / "packed_softmix_step_lines.png", dpi=200)
    plt.close(fig)


def save_heatmaps(results, output_dir: Path):
    for key, filename, title in [
        ("soft_feedback", "packed_softmix_soft_feedback_heatmap.png", "Soft Feedback Trigger Rate"),
        ("entropy", "packed_softmix_entropy_heatmap.png", "Mean Entropy by Step"),
    ]:
        rows = []
        labels = []
        for name, payload in results.items():
            if key not in payload:
                continue
            rows.append(payload[key].mean(axis=0))
            labels.append(name)
        if not rows:
            continue
        mat = np.stack(rows, axis=0)
        fig, ax = plt.subplots(figsize=(9, 2.5 + 0.5 * len(labels)))
        im = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xticks(np.arange(mat.shape[1]))
        ax.set_xlabel("Generation Step")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        plt.close(fig)


def save_scatter_plots(results, output_dir: Path):
    if "packed" not in results:
        return
    packed = results["packed"]
    hard = results.get("hard", {})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if "entropy" in packed:
        x = packed["entropy"][:, 0]
        y = np.repeat(np.asarray(packed["full_chunk_mae_mean"]), x.shape[0])
        c = packed.get("soft_feedback", np.ones_like(packed["entropy"]))[:, 0] if "soft_feedback" in packed else x
        axes[0].scatter(x, y, c=c, cmap="viridis", alpha=0.6, s=16)
        axes[0].set_title("Boundary Entropy vs Packed MAE")
        axes[0].set_xlabel("Boundary Entropy")
        axes[0].set_ylabel("Full-Chunk MAE Mean")
        axes[0].grid(True, alpha=0.3)

    names = ["hard", "packed"]
    full_vals = [hard.get("full_chunk_mae_mean", np.nan), packed.get("full_chunk_mae_mean", np.nan)]
    front_vals = [hard.get("front_horizon_mae_mean", np.nan), packed.get("front_horizon_mae_mean", np.nan)]
    x = np.arange(len(names))
    axes[1].scatter(x, full_vals, s=80, label="full_chunk_mae")
    axes[1].scatter(x, front_vals, s=80, label="front_horizon_mae")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_title("Hard vs Packed Metric Scatter")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "packed_softmix_scatter.png", dpi=200)
    plt.close(fig)


def save_summary(results, load_result, output_dir: Path):
    summary = {
        "metrics": {},
        "load_state_dict": {
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
        },
    }
    for name, payload in results.items():
        summary["metrics"][name] = {
            "front_horizon_mae_mean": payload["front_horizon_mae_mean"],
            "front_horizon_mae_std": payload["front_horizon_mae_std"],
            "full_chunk_mae_mean": payload["full_chunk_mae_mean"],
            "full_chunk_mae_std": payload["full_chunk_mae_std"],
        }
        if "entropy" in payload:
            summary["metrics"][name]["boundary_entropy_mean"] = float(payload["entropy"][:, 0].mean())
            summary["metrics"][name]["step_entropy_mean"] = payload["entropy"].mean(axis=0).tolist()
        if "top1_prob" in payload:
            summary["metrics"][name]["step_top1_prob_mean"] = payload["top1_prob"].mean(axis=0).tolist()
        if "top1_margin" in payload:
            summary["metrics"][name]["step_top1_margin_mean"] = payload["top1_margin"].mean(axis=0).tolist()
        if "soft_feedback" in payload:
            summary["metrics"][name]["soft_feedback_rate_mean"] = float(payload["soft_feedback"].mean())
            summary["metrics"][name]["step_soft_feedback_rate"] = payload["soft_feedback"].mean(axis=0).tolist()

    (output_dir / "packed_softmix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--entropy-threshold", type=float, default=0.0)
    parser.add_argument("--soft-top-n", type=int, default=2)
    parser.add_argument("--soft-top-p", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--candidate-strategy", choices=["topk", "topp"], default="topk")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    model, cfg, load_result = load_model(Path(args.checkpoint), args.device)
    dataset = build_dataset_from_cfg(cfg["task"])
    model.preprocess_dataset(dataset, use_tqdm=False)
    batches = collect_batches(dataset, batch_size=args.batch_size, num_batches=args.num_batches)

    results = {}
    for variant in ["hard", "packed"]:
        configure_variant(model, variant, args)
        results[variant] = evaluate_variant(model, batches, args.device)

    save_summary(results, load_result, output_dir)
    save_line_plot(results, output_dir)
    save_heatmaps(results, output_dir)
    save_scatter_plots(results, output_dir)

    print(f"saved visualization to {output_dir}")


if __name__ == "__main__":
    main()
