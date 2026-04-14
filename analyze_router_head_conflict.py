import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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


def flatten_grads(params) -> torch.Tensor:
    chunks = []
    for param in params:
        if param.grad is None:
            chunks.append(torch.zeros(param.numel(), device=param.device, dtype=param.dtype))
        else:
            chunks.append(param.grad.detach().reshape(-1))
    if not chunks:
        return torch.empty(0)
    return torch.cat(chunks)


def cosine_stats(task_to_grad: dict) -> dict:
    task_ids = sorted(task_to_grad.keys())
    cosines = []
    for i, task_i in enumerate(task_ids):
        gi = task_to_grad[task_i]
        for task_j in task_ids[i + 1:]:
            gj = task_to_grad[task_j]
            denom = gi.norm() * gj.norm()
            if float(denom.item()) == 0.0:
                cosine = 0.0
            else:
                cosine = float(torch.dot(gi, gj).item() / denom.item())
            cosines.append(cosine)
    if not cosines:
        return {"mean_cosine": 0.0, "mean_abs_cosine": 0.0, "negative_rate": 0.0, "num_pairs": 0}
    arr = np.asarray(cosines, dtype=np.float64)
    return {
        "mean_cosine": float(arr.mean()),
        "mean_abs_cosine": float(np.abs(arr).mean()),
        "negative_rate": float((arr < 0).mean()),
        "num_pairs": int(arr.size),
    }


def get_param_groups(model):
    head = model.policy_prior.head
    if getattr(model.policy_prior, "head_type", "linear") == "router_moe":
        return {
            "base": list(head.base.parameters()),
            "router": list(head.router.parameters()) + list(head.input_norm.parameters()),
            "experts": list(head.experts.parameters()),
        }
    return {"head": list(head.parameters())}


def compute_hidden_grad(model, batch, device: str):
    data = TensorUtils.clone(batch)
    data = utils.map_tensor_to_device(data, device)
    data = model.preprocess_input(data, train_mode=True)
    with torch.no_grad():
        indices = model.autoencoder.get_indices(data["actions"]).long()
    obs_emb = model.obs_encode(data)
    obs_summary, obs_tokens = model._split_obs_embeddings(obs_emb)
    task_emb = model.get_task_emb(data)
    context = model._build_context(obs_tokens=obs_tokens, task_emb=task_emb)
    start_tokens = torch.ones((context.shape[0], 1), device=device, dtype=torch.long) * model.start_token
    x = torch.cat([start_tokens, indices[:, :-1]], dim=1)
    targets = indices.clone()
    hidden = model.policy_prior.encode_hidden(x, context)
    hidden.retain_grad()
    logits, head_aux = model.policy_prior.output_from_hidden(hidden, context, return_aux=True)
    loss = model.prior_nll(logits, targets, reduction="mean")
    router_aux_loss = torch.tensor(0.0, device=device)
    if isinstance(head_aux, dict) and len(head_aux) > 0:
        router_lb_weight = float(getattr(model.policy_prior, "router_load_balance_weight", 0.0))
        router_z_weight = float(getattr(model.policy_prior, "router_z_loss_weight", 0.0))
        if router_lb_weight > 0.0 and "load_balance_loss" in head_aux:
            router_aux_loss = router_aux_loss + router_lb_weight * head_aux["load_balance_loss"]
        if router_z_weight > 0.0 and "z_loss" in head_aux:
            router_aux_loss = router_aux_loss + router_z_weight * head_aux["z_loss"]
    total = loss + router_aux_loss
    model.zero_grad(set_to_none=True)
    total.backward()
    return hidden.grad.detach().reshape(-1), float(total.item())


def compute_group_grads(model, batch, device: str):
    data = TensorUtils.clone(batch)
    data = utils.map_tensor_to_device(data, device)
    model.zero_grad(set_to_none=True)
    loss, info = model.compute_loss(data)
    loss.backward()
    grads = {name: flatten_grads(params).detach().cpu() for name, params in get_param_groups(model).items()}
    return grads, float(info["loss"])


def analyze_checkpoint(checkpoint_path: str, batch_size: int, device: str):
    model, cfg = load_model(checkpoint_path, device)
    task_batches = load_task_batches(cfg, batch_size)
    group_task_grads = {}
    hidden_task_grads = {}
    task_loss_mean = {}

    for task_id, batch in task_batches.items():
        group_grads, loss_value = compute_group_grads(model, batch, device)
        hidden_grad, hidden_loss = compute_hidden_grad(model, batch, device)
        for name, grad in group_grads.items():
            group_task_grads.setdefault(name, {})
            group_task_grads[name][task_id] = grad
        hidden_task_grads[task_id] = hidden_grad.cpu()
        task_loss_mean[str(task_id)] = float((loss_value + hidden_loss) / 2.0)

    groups = {name: cosine_stats(task_grads) for name, task_grads in group_task_grads.items()}
    groups["hidden_feature"] = cosine_stats(hidden_task_grads)
    return {
        "checkpoint_path": checkpoint_path,
        "num_batches": 1,
        "groups": groups,
        "task_loss_mean": task_loss_mean,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--adapted-checkpoint", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.chdir("/home/robot/QueST")
    reset_seed(args.seed)
    baseline = analyze_checkpoint(args.baseline_checkpoint, args.batch_size, args.device)
    adapted = analyze_checkpoint(args.adapted_checkpoint, args.batch_size, args.device)
    output = {
        "baseline": baseline,
        "moe_adapted": adapted,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
