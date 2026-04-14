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


def evaluate_checkpoint(model, batches, device: str):
    metrics = {
        "front_horizon_mae": [],
        "full_chunk_mae": [],
        "loss": [],
        "nll_loss": [],
    }
    for batch in batches:
        batch_device = utils.map_tensor_to_device(copy.deepcopy(batch), device)
        with torch.no_grad():
            loss, info = model.compute_loss(batch_device)
            pred_actions = model.sample_actions(batch_device)
        pred_actions = torch.from_numpy(pred_actions).to(device).permute(1, 0, 2)
        gt_actions = batch_device["actions"][:, : pred_actions.shape[1], :]
        horizon = min(model.action_horizon, pred_actions.shape[1], gt_actions.shape[1])
        metrics["front_horizon_mae"].append(
            torch.abs(pred_actions[:, :horizon] - gt_actions[:, :horizon]).mean().item()
        )
        metrics["full_chunk_mae"].append(torch.abs(pred_actions - gt_actions).mean().item())
        metrics["loss"].append(float(loss.item()))
        metrics["nll_loss"].append(float(info["nll_loss"]))

    return {
        "front_horizon_mae_mean": float(np.mean(metrics["front_horizon_mae"])),
        "front_horizon_mae_std": float(np.std(metrics["front_horizon_mae"])),
        "full_chunk_mae_mean": float(np.mean(metrics["full_chunk_mae"])),
        "full_chunk_mae_std": float(np.std(metrics["full_chunk_mae"])),
        "loss_mean": float(np.mean(metrics["loss"])),
        "nll_loss_mean": float(np.mean(metrics["nll_loss"])),
        "num_batches": len(metrics["loss"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--linear-checkpoint", required=True)
    parser.add_argument("--router-checkpoint", required=True)
    parser.add_argument("--shared-basis-checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--demos-per-env", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    linear_model, linear_cfg = load_model(Path(args.linear_checkpoint), args.device)
    router_model, _ = load_model(Path(args.router_checkpoint), args.device)
    shared_model, _ = load_model(Path(args.shared_basis_checkpoint), args.device)

    dataset = build_dataset(linear_cfg, demos_per_env=args.demos_per_env)
    linear_model.preprocess_dataset(dataset, use_tqdm=False)
    batches = collect_batches(dataset, batch_size=args.batch_size, num_batches=args.num_batches)

    results = {
        "linear": evaluate_checkpoint(linear_model, batches, args.device),
        "router_moe": evaluate_checkpoint(router_model, batches, args.device),
        "router_moe_shared_basis": evaluate_checkpoint(shared_model, batches, args.device),
    }
    output_path = Path(args.output) if args.output else Path(args.shared_basis_checkpoint).with_suffix(".compare.json")
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
