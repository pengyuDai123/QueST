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
    "quest_tramoe_residual_current_short/residual_current_short_v1/cotracker_agentview_hi/0/stage_1"
)
DEFAULT_EVAL_DIR = Path(
    "/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/evaluate/libero/LIBERO_OBJECT/"
    "quest_tramoe_residual_current_short/residual_current_short_v1_eval10/cotracker_agentview_hi/0/stage_1"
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


def build_residual_cfg(base_cfg: dict, output_dir: Path) -> dict:
    cfg = copy.deepcopy(base_cfg)
    if len(output_dir.parts) >= 8:
        cfg["output_prefix"] = str(output_dir.parents[6])
        cfg["exp_name"] = output_dir.parents[2].name
        cfg["variant_name"] = output_dir.parents[1].name
        try:
            cfg["seed"] = int(output_dir.parents[0].name)
        except ValueError:
            cfg["seed"] = int(base_cfg.get("seed", 10000))
    else:
        cfg["output_prefix"] = str(output_dir.parent.parent)
        cfg["exp_name"] = output_dir.parent.name
        cfg["variant_name"] = None
        cfg["seed"] = int(base_cfg.get("seed", 10000))
    cfg["stage"] = 1
    cfg["make_unique_experiment_dir"] = False
    policy_prior = cfg["algo"]["policy"]["policy_prior"]
    policy_prior["head_type"] = "residual_current"
    policy_prior["residual_hidden_dim"] = int(policy_prior["n_embd"])
    policy_prior["residual_dropout"] = 0.1
    return cfg


def copy_base_head_weights(state_dict: dict, model) -> None:
    head = model.policy_prior.head
    if not hasattr(head, "base"):
        return
    with torch.no_grad():
        head.base.weight.copy_(state_dict["policy_prior.head.weight"])
        head.base.bias.copy_(state_dict["policy_prior.head.bias"])


def freeze_for_residual_current(model) -> int:
    for param in model.parameters():
        param.requires_grad = False
    trainable = []
    head = model.policy_prior.head
    for module in [head.input_norm, head.residual]:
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
            "residual_current_source_checkpoint": base_checkpoint,
        },
        str(save_path),
    )


def run_rollout(model, env_cfg: dict, device: str, rollouts_per_env: int, num_parallel_envs: int) -> dict:
    env_runner_cfg = copy.deepcopy(env_cfg)
    env_runner_cfg["rollouts_per_env"] = int(rollouts_per_env)
    env_runner_cfg["num_parallel_envs"] = int(num_parallel_envs)
    env_runner_cfg["env_factory"]["device"] = device
    env_runner = instantiate(OmegaConf.create(env_runner_cfg))
    model.eval()
    with torch.no_grad():
        return env_runner.run(model, n_video=0, do_tqdm=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--rollouts-per-env", type=int, default=10)
    parser.add_argument("--num-parallel-envs", type=int, default=5)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    reset_seed(args.seed)

    state = utils.load_state(args.base_checkpoint)
    base_cfg = state["config"]
    residual_cfg = build_residual_cfg(base_cfg, Path(args.output_dir))
    model_cfg = OmegaConf.create(copy.deepcopy(residual_cfg["algo"]["policy"]))
    model = instantiate(model_cfg, shape_meta=residual_cfg["task"]["shape_meta"])
    model.to(args.device)
    sync_module_device(model, args.device)
    utils.soft_load_state_dict(model, state["model"])
    copy_base_head_weights(state["model"], model)
    num_trainable = freeze_for_residual_current(model)
    print(f"[info] trainable parameters: {num_trainable}")

    dataset_cfg = OmegaConf.create(copy.deepcopy(residual_cfg["task"]["dataset"]))
    dataset = instantiate(dataset_cfg)
    model.preprocess_dataset(dataset, use_tqdm=False)

    dataloader_cfg = OmegaConf.create(copy.deepcopy(residual_cfg["train_dataloader"]))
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
        if step == 1 or step % args.log_interval == 0 or step == args.max_steps:
            print(
                f"[train] step={step:04d}/{args.max_steps} "
                f"loss={loss.item():.5f} nll={info['nll_loss']:.5f} l1={info['l1_loss']:.5f}"
            )

    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "multitask_model.pth"
    save_checkpoint(checkpoint_path, model, optimizer, residual_cfg, args.base_checkpoint, step)
    train_summary = {
        "base_checkpoint": args.base_checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "steps": step,
        "trainable_parameters": num_trainable,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "train_summary.json", "w") as f:
        json.dump(train_summary, f, indent=2)
    print(f"[info] saved checkpoint to {checkpoint_path}")

    if args.skip_eval:
        return

    rollout_results = run_rollout(
        model=model,
        env_cfg=residual_cfg["task"]["env_runner"],
        device=args.device,
        rollouts_per_env=args.rollouts_per_env,
        num_parallel_envs=args.num_parallel_envs,
    )
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    payload = {"checkpoint_path": str(checkpoint_path), **rollout_results}
    with open(eval_dir / "data.json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(eval_dir / "summary.txt", "w") as f:
        f.write(
            f"overall_success_rate={payload['rollout']['overall_success_rate']:.6f}\n"
            f"overall_average_reward={payload['rollout']['overall_average_reward']:.6f}\n"
            f"environments_solved={payload['rollout']['environments_solved']}\n"
        )
    print(
        "[eval] "
        f"success_rate={payload['rollout']['overall_success_rate']:.3f} "
        f"avg_reward={payload['rollout']['overall_average_reward']:.3f} "
        f"solved={payload['rollout']['environments_solved']}"
    )


if __name__ == "__main__":
    main()
