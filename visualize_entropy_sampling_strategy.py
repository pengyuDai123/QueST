import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from visualize_packed_soft_mixing import (
    build_dataset_from_cfg,
    collect_batches,
    evaluate_variant,
    load_model,
    set_seed,
)


def configure_dynamic_variant(model, args) -> None:
    prior = model.policy_prior
    if hasattr(prior, "configure_sampling"):
        prior.configure_sampling(sampling_mode="topk", top_p=args.top_p)
    prior.configure_adaptive_decoding(
        enabled=True,
        entropy_threshold=None,
        dynamic_entropy_enabled=True,
        dynamic_entropy_low_threshold=args.dynamic_low,
        dynamic_entropy_high_threshold=args.dynamic_high,
        dynamic_entropy_mid_top_n=args.mid_top_n,
        dynamic_entropy_high_top_n=args.high_top_n,
        soft_top_n=args.mid_top_n,
        soft_top_p=args.soft_top_p,
        candidate_strategy=args.candidate_strategy,
        levelwise_feedback_mode="packed",
        hybrid_alpha=0.5,
        anchor_scale=0.0,
        persistence_window=0,
        delayed_commitment=False,
        boundary_only=args.boundary_only,
        trigger_only=False,
    )


def derive_strategy_matrix(entropy: np.ndarray, low: float, high: float, boundary_only: bool) -> np.ndarray:
    strategy = np.zeros_like(entropy, dtype=np.int64)
    if boundary_only:
        step_mask = np.zeros(entropy.shape[1], dtype=bool)
        step_mask[0] = True
    else:
        step_mask = np.ones(entropy.shape[1], dtype=bool)
    for step in range(entropy.shape[1]):
        if not step_mask[step]:
            continue
        strategy[:, step] = np.where(
            entropy[:, step] >= high,
            2,
            np.where(entropy[:, step] >= low, 1, 0),
        )
    return strategy


def save_entropy_line_plot(hard_entropy: np.ndarray, dynamic_entropy: np.ndarray, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(hard_entropy.shape[1]), hard_entropy.mean(axis=0), marker="o", label="hard")
    ax.plot(np.arange(dynamic_entropy.shape[1]), dynamic_entropy.mean(axis=0), marker="o", label="dynamic_packed")
    ax.set_xlabel("Generation Step")
    ax.set_ylabel("Mean Entropy")
    ax.set_title("Inference Entropy Change by Step")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "entropy_change_line.png", dpi=220)
    plt.close(fig)


def save_strategy_heatmap(strategy: np.ndarray, output_dir: Path) -> None:
    labels = ["hard", "soft-top2", "soft-top4"]
    proportions = np.stack([(strategy == idx).mean(axis=0) for idx in range(len(labels))], axis=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(proportions, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(strategy.shape[1]))
    ax.set_xlabel("Generation Step")
    ax.set_title("Entropy-Driven Sampling Strategy by Step")
    fig.colorbar(im, ax=ax, label="Proportion")
    fig.tight_layout()
    fig.savefig(output_dir / "entropy_strategy_heatmap.png", dpi=220)
    plt.close(fig)


def save_summary(hard_results, dynamic_results, strategy: np.ndarray, args, output_dir: Path) -> None:
    summary = {
        "dynamic_rule": {
            "low_threshold": args.dynamic_low,
            "high_threshold": args.dynamic_high,
            "mid_top_n": args.mid_top_n,
            "high_top_n": args.high_top_n,
            "boundary_only": args.boundary_only,
        },
        "hard": {
            "front_horizon_mae_mean": hard_results["front_horizon_mae_mean"],
            "full_chunk_mae_mean": hard_results["full_chunk_mae_mean"],
            "step_entropy_mean": hard_results["entropy"].mean(axis=0).tolist(),
        },
        "dynamic_packed": {
            "front_horizon_mae_mean": dynamic_results["front_horizon_mae_mean"],
            "full_chunk_mae_mean": dynamic_results["full_chunk_mae_mean"],
            "step_entropy_mean": dynamic_results["entropy"].mean(axis=0).tolist(),
            "step_strategy_proportion": {
                "hard": (strategy == 0).mean(axis=0).tolist(),
                "soft_top2": (strategy == 1).mean(axis=0).tolist(),
                "soft_top4": (strategy == 2).mean(axis=0).tolist(),
            },
        },
    }
    (output_dir / "entropy_strategy_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--soft-top-p", type=float, default=0.9)
    parser.add_argument("--candidate-strategy", choices=["topk", "topp"], default="topk")
    parser.add_argument("--dynamic-low", type=float, default=0.25)
    parser.add_argument("--dynamic-high", type=float, default=0.38)
    parser.add_argument("--mid-top-n", type=int, default=2)
    parser.add_argument("--high-top-n", type=int, default=4)
    parser.add_argument("--boundary-only", action="store_true", default=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    model, cfg, _ = load_model(Path(args.checkpoint), args.device)
    dataset = build_dataset_from_cfg(cfg["task"])
    model.preprocess_dataset(dataset, use_tqdm=False)
    batches = collect_batches(dataset, batch_size=args.batch_size, num_batches=args.num_batches)

    if hasattr(model.policy_prior, "disable_adaptive_decoding"):
        model.policy_prior.disable_adaptive_decoding()
    hard_results = evaluate_variant(model, batches, args.device)

    configure_dynamic_variant(model, args)
    dynamic_results = evaluate_variant(model, batches, args.device)

    strategy = derive_strategy_matrix(
        dynamic_results["entropy"],
        low=args.dynamic_low,
        high=args.dynamic_high,
        boundary_only=args.boundary_only,
    )
    save_entropy_line_plot(hard_results["entropy"], dynamic_results["entropy"], output_dir)
    save_strategy_heatmap(strategy, output_dir)
    save_summary(hard_results, dynamic_results, strategy, args, output_dir)
    print(f"saved dynamic entropy strategy visualization to {output_dir}")


if __name__ == "__main__":
    main()
