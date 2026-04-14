import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import quest.utils.utils as utils


ROOT = Path("/home/robot/QueST")
DEFAULT_BASE_CKPT = Path(
    "/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/"
    "quest_tramoe/tramoe_full_v4/cotracker_agentview_hi/0/stage_1/multitask_model.pth"
)
DEFAULT_OUTPUT_DIR = Path(
    "/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/"
    "quest_tramoe_router_moe_short/router_moe_short_v1/cotracker_agentview_hi/0/stage_1"
)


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


def build_router_cfg(base_cfg: dict, output_dir: Path, args) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["output_prefix"] = str(output_dir.parents[6])
    cfg["exp_name"] = output_dir.parents[2].name
    cfg["variant_name"] = output_dir.parents[1].name
    cfg["seed"] = int(output_dir.parents[0].name)
    cfg["stage"] = 1
    cfg["make_unique_experiment_dir"] = False
    policy_prior = cfg["algo"]["policy"]["policy_prior"]
    policy_prior["head_type"] = "router_moe"
    policy_prior["num_experts"] = int(args.num_experts)
    policy_prior["expert_dropout"] = float(args.expert_dropout)
    policy_prior["router_temperature"] = float(args.router_temperature)
    policy_prior["router_load_balance_weight"] = float(args.router_load_balance_weight)
    policy_prior["router_z_loss_weight"] = float(args.router_z_loss_weight)
    return cfg


def copy_base_head_weights(state_dict: dict, model) -> None:
    head = model.policy_prior.head
    if not hasattr(head, "base"):
        return
    with torch.no_grad():
        head.base.weight.copy_(state_dict["policy_prior.head.weight"])
        head.base.bias.copy_(state_dict["policy_prior.head.bias"])


def freeze_for_router_moe(model) -> int:
    for param in model.parameters():
        param.requires_grad = False
    head = model.policy_prior.head
    trainable_modules = [head.input_norm, head.router, head.experts]
    trainable = []
    for module in trainable_modules:
        for param in module.parameters():
            param.requires_grad = True
            trainable.append(param)
    return sum(p.numel() for p in trainable)


def save_checkpoint(save_path: Path, model, optimizer, cfg: dict, base_checkpoint: str, steps: int) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    utils.save_state(
        {
            "model": model,
            "optimizers": [optimizer],
            "schedulers": [],
            "scaler": None,
            "epoch": 0,
            "stage": 1,
            "steps": steps,
            "wandb_id": None,
            "experiment_dir": str(save_path.parent),
            "experiment_name": save_path.parent.name,
            "config": cfg,
            "router_moe_source_checkpoint": base_checkpoint,
        },
        str(save_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--expert-dropout", type=float, default=0.1)
    parser.add_argument("--router-temperature", type=float, default=1.0)
    parser.add_argument("--router-load-balance-weight", type=float, default=0.01)
    parser.add_argument("--router-z-loss-weight", type=float, default=1e-3)
    args = parser.parse_args()

    os.chdir(ROOT)
    reset_seed(args.seed)

    state = utils.load_state(args.base_checkpoint)
    router_cfg = build_router_cfg(state["config"], Path(args.output_dir), args)
    model_cfg = OmegaConf.create(copy.deepcopy(router_cfg["algo"]["policy"]))
    model = instantiate(model_cfg, shape_meta=router_cfg["task"]["shape_meta"])
    model.to(args.device)
    sync_module_device(model, args.device)
    utils.soft_load_state_dict(model, state["model"])
    copy_base_head_weights(state["model"], model)
    num_trainable = freeze_for_router_moe(model)
    print(f"[info] trainable parameters: {num_trainable}")

    dataset_cfg = OmegaConf.create(copy.deepcopy(router_cfg["task"]["dataset"]))
    dataset = instantiate(dataset_cfg)
    model.preprocess_dataset(dataset, use_tqdm=False)

    dataloader_cfg = OmegaConf.create(copy.deepcopy(router_cfg["train_dataloader"]))
    dataloader_cfg.batch_size = args.batch_size
    dataloader_cfg.shuffle = True
    dataloader_cfg.num_workers = args.num_workers
    dataloader_cfg.persistent_workers = args.num_workers > 0
    if args.num_workers == 0 and "multiprocessing_context" in dataloader_cfg:
        del dataloader_cfg["multiprocessing_context"]
    train_dataloader = instantiate(dataloader_cfg, dataset=dataset)

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    model.train()
    step = 0
    losses = []
    router_entropy = []
    router_aux = []
    data_iter = iter(train_dataloader)
    while step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            batch = next(data_iter)
        batch = utils.map_tensor_to_device(batch, args.device)
        optimizer.zero_grad(set_to_none=True)
        loss, info = model.compute_loss(batch)
        loss.backward()
        optimizer.step()
        step += 1
        losses.append(float(loss.item()))
        router_entropy.append(float(info.get("router_entropy", 0.0)))
        router_aux.append(float(info.get("router_aux_loss", 0.0)))
        if step == 1 or step % args.log_interval == 0 or step == args.max_steps:
            print(
                f"[train] step={step:04d}/{args.max_steps} "
                f"loss={loss.item():.5f} nll={info['nll_loss']:.5f} "
                f"router_aux={info.get('router_aux_loss', 0.0):.5f} "
                f"entropy={info.get('router_entropy', 0.0):.5f}"
            )

    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "multitask_model.pth"
    save_checkpoint(checkpoint_path, model, optimizer, router_cfg, args.base_checkpoint, step)
    summary = {
        "base_checkpoint": args.base_checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "steps": step,
        "trainable_parameters": num_trainable,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "router_entropy_last": router_entropy[-1] if router_entropy else None,
        "router_entropy_mean": float(np.mean(router_entropy)) if router_entropy else None,
        "router_aux_last": router_aux[-1] if router_aux else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[info] saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
