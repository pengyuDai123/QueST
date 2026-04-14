import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data._utils.collate import default_collate

import quest.utils.tensor_utils as TensorUtils
import quest.utils.utils as utils


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_module_device(module, device: str) -> None:
    if hasattr(module, "device"):
        try:
            module.device = device
        except (AttributeError, TypeError):
            pass
    for child in module.children():
        sync_module_device(child, device)


def load_model(checkpoint_path: str, device: str):
    state = utils.load_state(checkpoint_path)
    cfg = state["config"]
    model = instantiate(cfg["algo"]["policy"], shape_meta=cfg["task"]["shape_meta"])
    model.to(device)
    sync_module_device(model, device)
    model.eval()
    model.load_state_dict(state["model"])
    return model, cfg


def load_task_batches(cfg: dict, batch_size: int):
    dataset = instantiate(cfg["task"]["dataset"])
    subdatasets = getattr(dataset, "datasets", None)
    if subdatasets is None:
        raise ValueError("Expected ConcatDataset with per-task subdatasets.")
    task_batches = {}
    for task_id, subdataset in enumerate(subdatasets):
        samples = [subdataset[i] for i in range(min(batch_size, len(subdataset)))]
        task_batches[task_id] = default_collate(samples)
    return task_batches


def extract_router_probs(model, batch, device: str) -> torch.Tensor:
    data = TensorUtils.clone(batch)
    data = utils.map_tensor_to_device(data, device)
    data = model.preprocess_input(data, train_mode=False)
    with torch.no_grad():
        indices = model.autoencoder.get_indices(data["actions"]).long()
        context = model.get_context(data, train_mode=False)
        start_tokens = torch.ones((context.shape[0], 1), device=device, dtype=torch.long) * model.start_token
        x = torch.cat([start_tokens, indices[:, :-1]], dim=1)
        hidden = model.policy_prior.encode_hidden(x, context)
        head = model.policy_prior.head
        normalized = head.input_norm(hidden)
        router_logits = head.router(normalized) / head.temperature
        router_probs = torch.softmax(router_logits, dim=-1)
    return router_probs


def summarize_router_usage(router_probs: torch.Tensor) -> dict:
    flat_probs = router_probs.reshape(-1, router_probs.shape[-1])
    top1 = torch.argmax(flat_probs, dim=-1)
    num_experts = flat_probs.shape[-1]
    top1_counts = torch.bincount(top1, minlength=num_experts).float()
    top1_fraction = (top1_counts / top1_counts.sum().clamp_min(1.0)).cpu().tolist()
    mean_probs = flat_probs.mean(dim=0).cpu().tolist()
    entropy = (-flat_probs * torch.log(flat_probs.clamp_min(1e-8))).sum(dim=-1)
    return {
        "num_tokens": int(flat_probs.shape[0]),
        "num_experts": int(num_experts),
        "top1_fraction": top1_fraction,
        "mean_probs": mean_probs,
        "entropy_mean": float(entropy.mean().item()),
        "entropy_std": float(entropy.std().item()),
        "dead_expert_threshold_1pct": int(sum(v < 0.01 for v in top1_fraction)),
        "active_experts_threshold_5pct": int(sum(v >= 0.05 for v in top1_fraction)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.chdir("/home/robot/QueST")
    reset_seed(args.seed)
    model, cfg = load_model(args.checkpoint, args.device)
    if getattr(model.policy_prior, "head_type", None) != "router_moe":
        raise ValueError("Checkpoint does not use router_moe head.")
    task_batches = load_task_batches(cfg, args.batch_size)

    overall_probs = []
    per_task = {}
    for task_id, batch in task_batches.items():
        probs = extract_router_probs(model, batch, args.device).cpu()
        overall_probs.append(probs)
        per_task[str(task_id)] = summarize_router_usage(probs)

    overall = summarize_router_usage(torch.cat(overall_probs, dim=0))
    output = {
        "checkpoint_path": args.checkpoint,
        "overall": overall,
        "per_task": per_task,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
