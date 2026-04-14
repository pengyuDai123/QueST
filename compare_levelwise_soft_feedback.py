import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import quest.utils.utils as utils


VARIANTS = {
    "baseline": None,
    "packed": "packed",
    "factorized": "factorized",
    "hybrid": "hybrid",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_variant(model, variant_name: str, args) -> None:
    prior = model.policy_prior
    if hasattr(prior, "configure_sampling"):
        prior.configure_sampling(sampling_mode="topk", top_p=args.top_p)
    if VARIANTS[variant_name] is None:
        if hasattr(prior, "disable_adaptive_decoding"):
            prior.disable_adaptive_decoding()
        return
    prior.configure_adaptive_decoding(
        enabled=True,
        entropy_threshold=args.entropy_threshold,
        soft_top_n=args.soft_top_n,
        soft_top_p=args.soft_top_p,
        candidate_strategy=args.candidate_strategy,
        levelwise_feedback_mode=VARIANTS[variant_name],
        hybrid_alpha=args.hybrid_alpha,
        anchor_scale=args.anchor_scale,
        persistence_window=args.persistence_window,
        delayed_commitment=args.delayed_commitment,
        boundary_only=args.boundary_only,
        trigger_only=args.trigger_only,
    )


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--entropy-threshold", type=float, default=0.0)
    parser.add_argument("--soft-top-n", type=int, default=4)
    parser.add_argument("--soft-top-p", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--candidate-strategy", choices=["topk", "topp"], default="topk")
    parser.add_argument("--hybrid-alpha", type=float, default=0.5)
    parser.add_argument("--anchor-scale", type=float, default=0.0)
    parser.add_argument("--persistence-window", type=int, default=0)
    parser.add_argument("--delayed-commitment", action="store_true")
    parser.add_argument("--boundary-only", action="store_true", default=True)
    parser.add_argument("--trigger-only", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    checkpoint_path = Path(args.checkpoint)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    cfg = OmegaConf.create(state_dict["config"])
    model = instantiate(cfg["algo"]["policy"], shape_meta=cfg["task"]["shape_meta"])
    model.load_state_dict(state_dict["model"])
    model.to(args.device)
    model.eval()

    dataset = instantiate(cfg["task"]["dataset"])
    model.preprocess_dataset(dataset, use_tqdm=False)
    batches = collect_batches(dataset, batch_size=args.batch_size, num_batches=args.num_batches)

    results = {}
    for variant_name in VARIANTS:
        configure_variant(model, variant_name, args)
        metrics = {
            "front_horizon_mae": [],
            "full_chunk_mae": [],
            "boundary_entropy": [],
            "soft_feedback_rate": [],
        }
        for batch in batches:
            batch_device = utils.map_tensor_to_device(copy.deepcopy(batch), args.device)
            with torch.no_grad():
                pred_actions = model.sample_actions(batch_device)
            pred_actions = torch.from_numpy(pred_actions).to(args.device).permute(1, 0, 2)
            gt_actions = batch_device["actions"][:, : pred_actions.shape[1], :]
            horizon = min(model.action_horizon, pred_actions.shape[1], gt_actions.shape[1])
            metrics["front_horizon_mae"].append(
                torch.abs(pred_actions[:, :horizon] - gt_actions[:, :horizon]).mean().item()
            )
            metrics["full_chunk_mae"].append(torch.abs(pred_actions - gt_actions).mean().item())

            diag = model.pop_last_generation_diagnostics()
            if diag is not None:
                entropy = np.asarray(diag["entropy"])
                metrics["boundary_entropy"].append(float(entropy[:, 0].mean()))
                if "soft_feedback" in diag:
                    metrics["soft_feedback_rate"].append(float(np.asarray(diag["soft_feedback"]).mean()))

        result = {
            "front_horizon_mae_mean": float(np.mean(metrics["front_horizon_mae"])),
            "front_horizon_mae_std": float(np.std(metrics["front_horizon_mae"])),
            "full_chunk_mae_mean": float(np.mean(metrics["full_chunk_mae"])),
            "full_chunk_mae_std": float(np.std(metrics["full_chunk_mae"])),
            "boundary_entropy_mean": float(np.mean(metrics["boundary_entropy"])) if metrics["boundary_entropy"] else None,
            "soft_feedback_rate_mean": float(np.mean(metrics["soft_feedback_rate"])) if metrics["soft_feedback_rate"] else 0.0,
        }
        results[variant_name] = result
        print(f"{variant_name}: {json.dumps(result, ensure_ascii=False)}")

    output_path = Path(args.output) if args.output else checkpoint_path.with_suffix(".levelwise_soft_feedback.json")
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
