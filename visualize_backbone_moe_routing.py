import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

import quest.utils.utils as utils


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(checkpoint_path: Path, device: str):
    state = torch.load(checkpoint_path, map_location="cpu")
    cfg = OmegaConf.create(state["config"])
    model = instantiate(cfg["algo"]["policy"], shape_meta=cfg["task"]["shape_meta"])
    utils.soft_load_state_dict(model, state["model"])
    model.to(device)
    model.eval()
    model.use_augmentation = False
    return model, cfg


def build_dataset(cfg, demos_per_env: int):
    dataset_cfg = OmegaConf.create(copy.deepcopy(cfg["task"]["dataset"]))
    dataset_cfg["n_demos"] = int(demos_per_env)
    return instantiate(dataset_cfg)


def collect_batches(dataset, batch_size: int, num_batches: int):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    batches = []
    for idx, batch in enumerate(loader):
        batches.append(batch)
        if idx + 1 >= num_batches:
            break
    return batches


def find_moe_modules(model):
    modules = {}
    for name, module in model.policy_prior.named_modules():
        if name.endswith("moe_ffn") and hasattr(module, "gate"):
            modules[name] = module
    if not modules:
        raise RuntimeError("No backbone MoE modules with a gate were found.")
    return modules


def make_hook(name, cache):
    def hook(module, inputs, kwargs):
        x = inputs[0].detach()
        router_context = kwargs.get("router_context")
        if getattr(module, "router_context_dim", 0) > 0:
            if router_context is None:
                router_context = torch.zeros(
                    x.shape[0],
                    x.shape[1],
                    module.router_context_dim,
                    device=x.device,
                    dtype=x.dtype,
                )
            gate_input = torch.cat([x, router_context.detach()], dim=-1)
        else:
            gate_input = x
        gate_logits = module.gate(gate_input)
        gate_probs = torch.softmax(gate_logits, dim=-1)
        cache[name] = {
            "hidden": x.detach().cpu(),
            "gate_probs": gate_probs.detach().cpu(),
            "top1": torch.argmax(gate_probs, dim=-1).detach().cpu(),
        }

    return hook


def render_heatmap(array, title, xlabel, ylabel, out_path, xlabels=None, ylabels=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(array, aspect="auto", cmap="viridis")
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


def render_position_lineplot(position_prob, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(position_prob.shape[0])
    for expert_idx in range(position_prob.shape[1]):
        ax.plot(positions, position_prob[:, expert_idx], marker="o", label=f"expert {expert_idx}")
    ax.set_title(title)
    ax.set_xlabel("token position")
    ax.set_ylabel("mean routing probability")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_boundary_bar(boundary_matrix, title, out_path):
    labels = ["start", "interior", "end"]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(8, 5))
    for expert_idx in range(boundary_matrix.shape[1]):
        ax.bar(x + expert_idx * width, boundary_matrix[:, expert_idx], width=width, label=f"expert {expert_idx}")
    ax.set_xticks(x + width * (boundary_matrix.shape[1] - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean routing probability")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_tsne(hidden_array, expert_labels, task_labels, title, out_path, seed):
    num_points = hidden_array.shape[0]
    perplexity = min(30, max(5, num_points // 20))
    embedding = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=seed,
    ).fit_transform(hidden_array)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    scatter0 = axes[0].scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=expert_labels,
        cmap="tab10",
        s=8,
        alpha=0.8,
    )
    axes[0].set_title(f"{title} colored by expert")
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    fig.colorbar(scatter0, ax=axes[0], fraction=0.046, pad=0.04)

    scatter1 = axes[1].scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=task_labels,
        cmap="tab20",
        s=8,
        alpha=0.8,
    )
    axes[1].set_title(f"{title} colored by task")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    fig.colorbar(scatter1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--demos-per-env", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tsne-max-points", type=int, default=2000)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, cfg = load_model(Path(args.checkpoint), args.device)
    dataset = build_dataset(cfg, demos_per_env=args.demos_per_env)
    model.preprocess_dataset(dataset, use_tqdm=False)
    batches = collect_batches(dataset, batch_size=args.batch_size, num_batches=args.num_batches)

    moe_modules = find_moe_modules(model)
    hook_cache = {}
    hooks = [
        module.register_forward_pre_hook(make_hook(name, hook_cache), with_kwargs=True)
        for name, module in moe_modules.items()
    ]

    num_tasks = int(cfg["task"]["n_tasks"])
    layer_stats = {}
    for name, module in moe_modules.items():
        num_experts = int(module.num_experts)
        layer_stats[name] = {
            "task_prob_sum": np.zeros((num_tasks, num_experts), dtype=np.float64),
            "task_top1_count": np.zeros((num_tasks, num_experts), dtype=np.float64),
            "task_sample_count": np.zeros(num_tasks, dtype=np.float64),
            "position_prob_sum": None,
            "position_count": 0.0,
            "hidden_samples": [],
            "expert_labels": [],
            "task_labels": [],
        }

    for batch in batches:
        hook_cache.clear()
        batch_device = utils.map_tensor_to_device(copy.deepcopy(batch), args.device)
        with torch.no_grad():
            model.compute_loss(batch_device)

        task_ids = batch["task_id"].numpy()
        for name, cached in hook_cache.items():
            gate_probs = cached["gate_probs"].numpy()  # (B, T, E)
            top1 = cached["top1"].numpy()  # (B, T)
            hidden = cached["hidden"].numpy()  # (B, T, D)
            stats = layer_stats[name]

            if stats["position_prob_sum"] is None:
                stats["position_prob_sum"] = np.zeros(gate_probs.shape[1:], dtype=np.float64)

            stats["position_prob_sum"] += gate_probs.mean(axis=0)
            stats["position_count"] += 1.0

            for sample_idx, task_id in enumerate(task_ids):
                sample_probs = gate_probs[sample_idx].mean(axis=0)
                sample_top1 = np.bincount(
                    top1[sample_idx].reshape(-1),
                    minlength=gate_probs.shape[-1],
                ).astype(np.float64)
                stats["task_prob_sum"][task_id] += sample_probs
                stats["task_top1_count"][task_id] += sample_top1
                stats["task_sample_count"][task_id] += 1.0

            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            flat_top1 = top1.reshape(-1)
            flat_task_ids = np.repeat(task_ids, hidden.shape[1])
            stats["hidden_samples"].append(flat_hidden)
            stats["expert_labels"].append(flat_top1)
            stats["task_labels"].append(flat_task_ids)

    for hook in hooks:
        hook.remove()

    summary = {}
    task_labels = [f"task_{i}" for i in range(num_tasks)]
    for name, stats in layer_stats.items():
        task_counts = np.clip(stats["task_sample_count"][:, None], a_min=1.0, a_max=None)
        task_prob = stats["task_prob_sum"] / task_counts
        top1_norm = stats["task_top1_count"] / np.clip(
            stats["task_top1_count"].sum(axis=1, keepdims=True),
            a_min=1.0,
            a_max=None,
        )
        position_prob = stats["position_prob_sum"] / max(stats["position_count"], 1.0)

        layer_slug = name.replace(".", "_")
        render_heatmap(
            task_prob,
            title=f"{name} task-expert mean routing prob",
            xlabel="expert",
            ylabel="task",
            out_path=output_dir / f"{layer_slug}_task_prob.png",
            xlabels=[f"e{i}" for i in range(task_prob.shape[1])],
            ylabels=task_labels,
        )
        render_heatmap(
            top1_norm,
            title=f"{name} task-expert top1 frequency",
            xlabel="expert",
            ylabel="task",
            out_path=output_dir / f"{layer_slug}_task_top1.png",
            xlabels=[f"e{i}" for i in range(top1_norm.shape[1])],
            ylabels=task_labels,
        )
        render_heatmap(
            position_prob,
            title=f"{name} position-expert mean routing prob",
            xlabel="expert",
            ylabel="token position",
            out_path=output_dir / f"{layer_slug}_position_prob.png",
            xlabels=[f"e{i}" for i in range(position_prob.shape[1])],
            ylabels=[str(i) for i in range(position_prob.shape[0])],
        )
        render_position_lineplot(
            position_prob,
            title=f"{name} expert usage across token positions",
            out_path=output_dir / f"{layer_slug}_position_line.png",
        )

        seq_len = position_prob.shape[0]
        if seq_len >= 4:
            start_idx = [0, 1]
            end_idx = [seq_len - 2, seq_len - 1]
            interior_idx = list(range(2, seq_len - 2))
        elif seq_len >= 3:
            start_idx = [0]
            end_idx = [seq_len - 1]
            interior_idx = list(range(1, seq_len - 1))
        else:
            start_idx = [0]
            end_idx = [seq_len - 1]
            interior_idx = []
        if len(interior_idx) == 0:
            interior = position_prob.mean(axis=0)
        else:
            interior = position_prob[interior_idx].mean(axis=0)
        boundary_matrix = np.stack(
            [
                position_prob[start_idx].mean(axis=0),
                interior,
                position_prob[end_idx].mean(axis=0),
            ],
            axis=0,
        )
        render_boundary_bar(
            boundary_matrix,
            title=f"{name} boundary vs interior expert usage",
            out_path=output_dir / f"{layer_slug}_boundary_bar.png",
        )

        hidden_samples = np.concatenate(stats["hidden_samples"], axis=0)
        expert_labels = np.concatenate(stats["expert_labels"], axis=0)
        sampled_task_labels = np.concatenate(stats["task_labels"], axis=0)
        if hidden_samples.shape[0] > args.tsne_max_points:
            select = np.random.choice(hidden_samples.shape[0], size=args.tsne_max_points, replace=False)
            hidden_samples = hidden_samples[select]
            expert_labels = expert_labels[select]
            sampled_task_labels = sampled_task_labels[select]
        render_tsne(
            hidden_samples,
            expert_labels,
            sampled_task_labels,
            title=f"{name} routed hidden states",
            out_path=output_dir / f"{layer_slug}_tsne.png",
            seed=args.seed,
        )

        dominant_expert = task_prob.argmax(axis=1).tolist()
        task_entropy = (-task_prob * np.log(np.clip(task_prob, 1e-8, None))).sum(axis=1)
        summary[name] = {
            "dominant_expert_per_task": dominant_expert,
            "task_entropy_mean": float(task_entropy.mean()),
            "task_entropy_std": float(task_entropy.std()),
            "boundary_matrix": boundary_matrix.tolist(),
            "position_prob_matrix": position_prob.tolist(),
            "task_prob_matrix": task_prob.tolist(),
            "task_top1_matrix": top1_norm.tolist(),
        }

    (output_dir / "routing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved visuals to {output_dir}")


if __name__ == "__main__":
    main()
