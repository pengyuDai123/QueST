import json
import os
import random
import sys

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import quest.utils.utils as utils


OmegaConf.register_new_resolver("eval", eval, replace=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def _reset_eval_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_module_device(module, device):
    if hasattr(module, "device"):
        try:
            module.device = device
        except (AttributeError, TypeError):
            pass
    for child in module.children():
        _sync_module_device(child, device)


def _summarize_rollouts(selected_rollouts, candidate_count):
    successes = [bool(item[0]) for item in selected_rollouts]
    rewards = [float(item[1]) for item in selected_rollouts]
    return {
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "average_reward": float(np.mean(rewards)) if rewards else 0.0,
        "candidate_rollouts": int(candidate_count),
        "num_rollouts": int(len(successes)),
        "num_successes": int(sum(successes)),
        "reward_sum": float(sum(rewards)),
        "any_success": bool(np.any(successes)) if successes else False,
        "complete": False,
    }


def _build_payload(checkpoint_path, env_names, per_env, env_runner, status, progress=None):
    visible_env_names = [env_name for env_name in env_names if env_name in per_env]
    completed_env_names = [
        env_name for env_name in visible_env_names if per_env[env_name]["complete"]
    ]
    total_rollouts = sum(per_env[env_name]["num_rollouts"] for env_name in visible_env_names)
    total_successes = sum(per_env[env_name]["num_successes"] for env_name in visible_env_names)
    total_reward_sum = sum(per_env[env_name]["reward_sum"] for env_name in visible_env_names)

    return {
        "checkpoint_path": checkpoint_path,
        "status": status,
        "completed_envs": len(completed_env_names),
        "total_envs": len(env_names),
        "progress": progress,
        "rollout": {
            "overall_success_rate": float(total_successes / total_rollouts) if total_rollouts else 0.0,
            "overall_average_reward": float(total_reward_sum / total_rollouts) if total_rollouts else 0.0,
            "environments_solved": int(
                sum(1 for env_name in completed_env_names if per_env[env_name]["any_success"])
            ),
            "candidate_rollouts_per_env": int(env_runner.rollouts_per_env),
            "selected_rollouts_per_env": int(
                min(env_runner.metric_rollouts_per_env, env_runner.rollouts_per_env)
            ),
            "rollout_selection": env_runner.rollout_selection,
        },
        "rollout_success_rate": {
            env_name: per_env[env_name]["success_rate"] for env_name in visible_env_names
        },
        "rollout_average_reward": {
            env_name: per_env[env_name]["average_reward"] for env_name in visible_env_names
        },
        "per_env_details": {
            env_name: per_env[env_name] for env_name in visible_env_names
        },
    }


def _write_outputs(save_dir, payload):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "data.json"), "w") as f:
        json.dump(payload, f, indent=2)

    rollout = payload["rollout"]
    lines = [
        f"checkpoint_path: {payload['checkpoint_path']}",
        f"status={payload.get('status', 'complete')}",
        f"completed_envs={payload.get('completed_envs', 0)}/{payload.get('total_envs', 0)}",
        f"overall_success_rate={rollout['overall_success_rate']:.6f}",
        f"overall_average_reward={rollout['overall_average_reward']:.6f}",
        f"environments_solved={rollout['environments_solved']}",
        f"candidate_rollouts_per_env={rollout['candidate_rollouts_per_env']}",
        f"selected_rollouts_per_env={rollout['selected_rollouts_per_env']}",
        f"rollout_selection={rollout['rollout_selection']}",
    ]

    progress = payload.get("progress")
    if progress is not None:
        lines.extend(
            [
                f"current_env={progress.get('current_env', '')}",
                f"current_env_completed_rollouts={progress.get('current_env_completed_rollouts', 0)}",
                f"current_env_target_rollouts={progress.get('current_env_target_rollouts', 0)}",
                f"current_env_selected_rollouts={progress.get('current_env_selected_rollouts', 0)}",
            ]
        )

    lines.extend(["", "[per_env_success_rate]"])
    for env_name, value in payload["rollout_success_rate"].items():
        lines.append(f"{env_name}={value:.6f}")

    with open(os.path.join(save_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


@hydra.main(config_path="config", config_name="evaluate", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    device = cfg.device
    seed = int(cfg.seed)

    save_dir, _ = utils.get_experiment_dir(cfg, evaluate=True, allow_overlap=True)
    os.makedirs(save_dir, exist_ok=True)

    if cfg.checkpoint_path is None:
        checkpoint_dir, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        checkpoint_path = utils.get_latest_checkpoint(checkpoint_dir)
    else:
        checkpoint_path = utils.get_latest_checkpoint(cfg.checkpoint_path)

    state_dict = utils.load_state(checkpoint_path)
    if "config" in state_dict:
        print("autoloading based on saved parameters")
        policy_cfg = utils.merge_policy_config_with_checkpoint(cfg, state_dict)
        model = instantiate(policy_cfg, shape_meta=cfg.task.shape_meta)
    else:
        model = instantiate(cfg.algo.policy, shape_meta=cfg.task.shape_meta)
    model.to(device)
    _sync_module_device(model, device)
    model.eval()
    model.load_state_dict(state_dict["model"])

    env_runner = instantiate(cfg.task.env_runner)
    env_names = env_runner.env_names
    per_env = {}

    print(f"[info] using task orders {env_runner.task_indices}")
    print("Saving to:", save_dir)
    print("Running verbose evaluation...")

    for env_name in env_names:
        _reset_eval_seed(seed)
        candidate_rollouts = []
        for rollout in env_runner.run_policy_in_env(env_name, model, render=False):
            candidate_rollouts.append(rollout)
            selected_rollouts = env_runner.select_rollouts_for_metrics(candidate_rollouts)
            per_env[env_name] = _summarize_rollouts(
                selected_rollouts,
                min(len(candidate_rollouts), env_runner.rollouts_per_env),
            )
            per_env[env_name]["complete"] = (
                len(candidate_rollouts) >= env_runner.rollouts_per_env
            )
            _write_outputs(
                save_dir,
                _build_payload(
                    checkpoint_path,
                    env_names,
                    per_env,
                    env_runner,
                    status="partial",
                    progress={
                        "current_env": env_name,
                        "current_env_completed_rollouts": int(len(candidate_rollouts)),
                        "current_env_target_rollouts": int(env_runner.rollouts_per_env),
                        "current_env_selected_rollouts": int(len(selected_rollouts)),
                    },
                ),
            )

        selected_rollouts = env_runner.select_rollouts_for_metrics(candidate_rollouts)
        per_env[env_name] = _summarize_rollouts(
            selected_rollouts,
            min(len(candidate_rollouts), env_runner.rollouts_per_env),
        )
        per_env[env_name]["complete"] = True

        print(
            f"[env] {env_name:>48s} | success_rate={per_env[env_name]['success_rate']:1.3f} | "
            f"avg_reward={per_env[env_name]['average_reward']:1.3f} | n={per_env[env_name]['num_rollouts']}",
            flush=True,
        )
        _write_outputs(
            save_dir,
            _build_payload(
                checkpoint_path,
                env_names,
                per_env,
                env_runner,
                status="partial",
                progress={
                    "current_env": env_name,
                    "current_env_completed_rollouts": int(len(candidate_rollouts)),
                    "current_env_target_rollouts": int(env_runner.rollouts_per_env),
                    "current_env_selected_rollouts": int(len(selected_rollouts)),
                },
            ),
        )

    payload = _build_payload(
        checkpoint_path, env_names, per_env, env_runner, status="complete", progress=None
    )
    print(
        f"[overall] success_rate={payload['rollout']['overall_success_rate']:.3f} | "
        f"avg_reward={payload['rollout']['overall_average_reward']:.3f} | "
        f"environments_solved={payload['rollout']['environments_solved']}",
        flush=True,
    )
    _write_outputs(save_dir, payload)


if __name__ == "__main__":
    main()
