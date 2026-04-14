import csv
import json
import math
import os
import random
from pathlib import Path

import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import quest.utils.utils as utils


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _reset_eval_seed(seed: int) -> None:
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


def _mean_or_nan(values):
    return float(np.mean(values)) if len(values) > 0 else float("nan")


def _jerk_from_actions(actions: np.ndarray, chunk_start_step: int, action_horizon: int) -> float:
    end_step = min(chunk_start_step + action_horizon, len(actions))
    chunk_actions = actions[chunk_start_step:end_step]
    if len(chunk_actions) < 2:
        return float("nan")
    deltas = np.diff(chunk_actions, axis=0)
    return float(np.linalg.norm(deltas, axis=-1).mean())


def _save_csv(path: str, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_entropy_heatmap(matrix, row_labels, col_labels, title, save_path):
    fig, ax = plt.subplots(figsize=(10, max(4, 0.6 * len(row_labels))))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Token Position In Skill Chunk")
    ax.set_ylabel("Task")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean Token Entropy")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _plot_entropy_lines(success_means, failure_means, save_path):
    positions = np.arange(len(success_means))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(positions, success_means, marker="o", label="Successful Rollouts")
    ax.plot(positions, failure_means, marker="o", label="Failed Rollouts")
    ax.set_xlabel("Token Position In Skill Chunk")
    ax.set_ylabel("Mean Token Entropy")
    ax.set_title("Entropy Profile Across Skill Tokens")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _plot_boundary_box(success_boundary, success_nonboundary, failure_boundary, failure_nonboundary, save_path):
    labels = [
        "Success\nBoundary",
        "Success\nNon-Boundary",
        "Failure\nBoundary",
        "Failure\nNon-Boundary",
    ]
    data = [success_boundary, success_nonboundary, failure_boundary, failure_nonboundary]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_ylabel("Token Entropy")
    ax.set_title("Boundary vs Non-Boundary Entropy")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _plot_boundary_vs_jerk(chunk_rows, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    success_x, success_y, failure_x, failure_y = [], [], [], []
    for row in chunk_rows:
        if math.isnan(row["chunk_action_jerk"]):
            continue
        if row["success"]:
            success_x.append(row["boundary_entropy"])
            success_y.append(row["chunk_action_jerk"])
        else:
            failure_x.append(row["boundary_entropy"])
            failure_y.append(row["chunk_action_jerk"])
    ax.scatter(success_x, success_y, alpha=0.5, label="Successful Rollouts")
    ax.scatter(failure_x, failure_y, alpha=0.5, label="Failed Rollouts")
    ax.set_xlabel("Boundary Token Entropy")
    ax.set_ylabel("Mean Action Jerk In Following Chunk")
    ax.set_title("Boundary Entropy vs Action Instability")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


@hydra.main(config_path="config", config_name="evaluate", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    device = cfg.device
    seed = int(cfg.seed)

    analysis_cfg = OmegaConf.to_container(cfg.get("analysis", {}), resolve=True)
    task_indices = analysis_cfg.get("task_indices", [2, 3, 4, 8, 9])
    sampling_mode = str(analysis_cfg.get("sampling_mode", "topk"))
    policy_temperature = analysis_cfg.get("policy_temperature", None)
    policy_beam_size = analysis_cfg.get("policy_beam_size", None)
    policy_top_p = analysis_cfg.get("policy_top_p", None)
    adaptive_enabled = bool(analysis_cfg.get("adaptive_enabled", False))
    entropy_threshold = analysis_cfg.get("entropy_threshold", None)
    soft_top_n = analysis_cfg.get("soft_top_n", None)
    soft_top_p = analysis_cfg.get("soft_top_p", None)
    candidate_strategy = str(analysis_cfg.get("candidate_strategy", "topk"))
    anchor_scale = analysis_cfg.get("anchor_scale", None)
    persistence_window = analysis_cfg.get("persistence_window", None)
    delayed_commitment = bool(analysis_cfg.get("delayed_commitment", False))
    boundary_only = bool(analysis_cfg.get("boundary_only", True))
    trigger_only = bool(analysis_cfg.get("trigger_only", False))
    tgca_enabled = bool(analysis_cfg.get("tgca_enabled", False))
    tgca_alpha = analysis_cfg.get("tgca_alpha", None)
    tgca_obs_mix = analysis_cfg.get("tgca_obs_mix", None)
    tgca_time_decay = analysis_cfg.get("tgca_time_decay", None)
    tgca_early_window = analysis_cfg.get("tgca_early_window", None)
    tgca_use_time = analysis_cfg.get("tgca_use_time", None)
    tgca_use_state_summary = analysis_cfg.get("tgca_use_state_summary", None)
    tgca_use_visual_summary = analysis_cfg.get("tgca_use_visual_summary", None)
    tgca_use_task_token = analysis_cfg.get("tgca_use_task_token", None)
    tgca_use_obs_summary = analysis_cfg.get("tgca_use_obs_summary", None)
    tgca_state_scale = analysis_cfg.get("tgca_state_scale", None)
    tgca_task_scale = analysis_cfg.get("tgca_task_scale", None)
    tgca_visual_scale = analysis_cfg.get("tgca_visual_scale", None)
    experiment_name = str(analysis_cfg.get("experiment_name", "baseline"))

    save_dir, _ = utils.get_experiment_dir(cfg, evaluate=True)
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
    if policy_temperature is not None and hasattr(model, "policy_prior"):
        model.policy_prior.temperature = float(policy_temperature)
    if policy_beam_size is not None and hasattr(model, "policy_prior"):
        model.policy_prior.beam_size = int(policy_beam_size)
    if hasattr(model, "policy_prior") and hasattr(model.policy_prior, "configure_sampling"):
        model.policy_prior.configure_sampling(sampling_mode=sampling_mode, top_p=policy_top_p)
    if sampling_mode == "greedy" and hasattr(model, "policy_prior"):
        model.policy_prior.get_indices_top_k = model.policy_prior.get_indices_greedy
    if hasattr(model, "policy_prior") and hasattr(model.policy_prior, "disable_adaptive_decoding"):
        model.policy_prior.disable_adaptive_decoding()
    if adaptive_enabled and hasattr(model, "policy_prior") and hasattr(model.policy_prior, "configure_adaptive_decoding"):
        model.policy_prior.configure_adaptive_decoding(
            enabled=True,
            entropy_threshold=entropy_threshold,
            soft_top_n=soft_top_n,
            soft_top_p=soft_top_p,
            candidate_strategy=candidate_strategy,
            anchor_scale=anchor_scale,
            persistence_window=persistence_window,
            delayed_commitment=delayed_commitment,
            boundary_only=boundary_only,
            trigger_only=trigger_only,
        )
    if hasattr(model, "policy_prior") and hasattr(model.policy_prior, "disable_tgca"):
        model.policy_prior.disable_tgca()
    if tgca_enabled and hasattr(model, "policy_prior") and hasattr(model.policy_prior, "configure_tgca"):
        model.policy_prior.configure_tgca(
            enabled=True,
            alpha=tgca_alpha,
            obs_mix=tgca_obs_mix,
            time_decay=tgca_time_decay,
            early_window=tgca_early_window,
            use_time=tgca_use_time,
            use_state_summary=tgca_use_state_summary,
            use_visual_summary=tgca_use_visual_summary,
            use_task_token=tgca_use_task_token,
            use_obs_summary=tgca_use_obs_summary,
            state_scale=tgca_state_scale,
            task_scale=tgca_task_scale,
            visual_scale=tgca_visual_scale,
        )

    env_runner = instantiate(cfg.task.env_runner)
    all_env_names = env_runner.env_names
    selected_env_names = [all_env_names[int(i)] for i in task_indices]
    env_runner.rollout_selection = "first"
    env_runner.metric_rollouts_per_env = env_runner.rollouts_per_env
    action_horizon = int(getattr(model, "action_horizon", 1))

    token_rows = []
    chunk_rows = []
    rollout_rows = []

    print("Saving to:", save_dir)
    print("Running transition entropy diagnostics...")
    print("Selected tasks:", selected_env_names)
    print("Experiment:", experiment_name)
    print("Sampling mode:", sampling_mode)
    print("Policy temperature:", getattr(model.policy_prior, "temperature", None))
    print("Policy beam size:", getattr(model.policy_prior, "beam_size", None))
    print("Policy top-p:", getattr(model.policy_prior, "top_p", None))
    print("Adaptive decoding:", adaptive_enabled)

    for env_name in selected_env_names:
        _reset_eval_seed(seed)
        env_rollouts = list(env_runner.run_policy_in_env(env_name, model, render=False, collect_diagnostics=True))
        env_rollouts = env_rollouts[: cfg.rollout.rollouts_per_env]
        for rollout_idx, (success, total_reward, episode, diagnostics) in enumerate(env_rollouts):
            actions = np.asarray(episode["actions"])
            rollout_rows.append(
                {
                    "task": env_name,
                    "rollout_idx": rollout_idx,
                    "success": int(bool(success)),
                    "total_reward": float(total_reward),
                    "num_chunks": len(diagnostics),
                }
            )
            for chunk in diagnostics:
                entropies = np.asarray(chunk["entropy"], dtype=np.float32)
                if entropies.size == 0:
                    continue
                boundary_entropy = float(entropies[0])
                nonboundary_entropy = float(entropies[1:].mean()) if entropies.size > 1 else float(entropies[0])
                chunk_action_jerk = _jerk_from_actions(actions, int(chunk["chunk_start_step"]), action_horizon)
                argmax_position = int(np.argmax(entropies))
                chunk_rows.append(
                    {
                        "task": env_name,
                        "rollout_idx": rollout_idx,
                        "success": int(bool(success)),
                        "chunk_index": int(chunk["chunk_index"]),
                        "chunk_start_step": int(chunk["chunk_start_step"]),
                        "boundary_entropy": boundary_entropy,
                        "nonboundary_entropy": nonboundary_entropy,
                        "entropy_spike": boundary_entropy - nonboundary_entropy,
                        "chunk_action_jerk": chunk_action_jerk,
                        "argmax_entropy_position": argmax_position,
                        "argmax_at_boundary": int(argmax_position == 0),
                    }
                )
                top1_probs = np.asarray(chunk["top1_prob"], dtype=np.float32)
                top1_margins = np.asarray(chunk["top1_margin"], dtype=np.float32)
                sampled_indices = np.asarray(chunk["sampled_indices"], dtype=np.int64)
                soft_feedback = np.asarray(chunk.get("soft_feedback", np.zeros_like(entropies)), dtype=np.float32)
                soft_entry = np.asarray(chunk.get("soft_entry", np.zeros_like(entropies)), dtype=np.float32)
                anchor_injected = np.asarray(chunk.get("anchor_injected", np.zeros_like(entropies)), dtype=np.float32)
                forced_commit = np.asarray(chunk.get("forced_commit", np.zeros_like(entropies)), dtype=np.float32)
                tgca_gate_mean = np.asarray(chunk.get("tgca_gate_mean", np.zeros_like(entropies)), dtype=np.float32)
                for token_pos, entropy in enumerate(entropies.tolist()):
                    token_rows.append(
                        {
                            "task": env_name,
                            "rollout_idx": rollout_idx,
                            "success": int(bool(success)),
                            "chunk_index": int(chunk["chunk_index"]),
                            "chunk_start_step": int(chunk["chunk_start_step"]),
                            "token_pos": int(token_pos),
                            "is_boundary": int(token_pos == 0),
                            "entropy": float(entropy),
                            "top1_prob": float(top1_probs[token_pos]),
                            "top1_margin": float(top1_margins[token_pos]),
                            "sampled_index": int(sampled_indices[token_pos]),
                            "soft_feedback": int(bool(soft_feedback[token_pos])),
                            "soft_entry": int(bool(soft_entry[token_pos])),
                            "anchor_injected": int(bool(anchor_injected[token_pos])),
                            "forced_commit": int(bool(forced_commit[token_pos])),
                            "tgca_gate_mean": float(tgca_gate_mean[token_pos]),
                        }
                    )

    if not token_rows:
        raise RuntimeError("No transition diagnostics were collected.")

    _save_csv(os.path.join(save_dir, "token_entropy_rows.csv"), token_rows)
    _save_csv(os.path.join(save_dir, "chunk_diagnostics.csv"), chunk_rows)
    _save_csv(os.path.join(save_dir, "rollout_rows.csv"), rollout_rows)

    token_positions = sorted({row["token_pos"] for row in token_rows})
    task_order = selected_env_names
    success_heatmap = np.full((len(task_order), len(token_positions)), np.nan, dtype=np.float32)
    failure_heatmap = np.full((len(task_order), len(token_positions)), np.nan, dtype=np.float32)

    success_boundary = []
    success_nonboundary = []
    failure_boundary = []
    failure_nonboundary = []

    for task_idx, task_name in enumerate(task_order):
        for pos_idx, token_pos in enumerate(token_positions):
            success_values = [
                row["entropy"]
                for row in token_rows
                if (row["task"] == task_name) and (row["token_pos"] == token_pos) and row["success"]
            ]
            failure_values = [
                row["entropy"]
                for row in token_rows
                if (row["task"] == task_name) and (row["token_pos"] == token_pos) and (not row["success"])
            ]
            success_heatmap[task_idx, pos_idx] = _mean_or_nan(success_values)
            failure_heatmap[task_idx, pos_idx] = _mean_or_nan(failure_values)

    for row in token_rows:
        if row["success"] and row["is_boundary"]:
            success_boundary.append(row["entropy"])
        elif row["success"]:
            success_nonboundary.append(row["entropy"])
        elif row["is_boundary"]:
            failure_boundary.append(row["entropy"])
        else:
            failure_nonboundary.append(row["entropy"])

    success_line = np.array([_mean_or_nan([row["entropy"] for row in token_rows if row["success"] and row["token_pos"] == pos]) for pos in token_positions])
    failure_line = np.array([_mean_or_nan([row["entropy"] for row in token_rows if (not row["success"]) and row["token_pos"] == pos]) for pos in token_positions])

    success_token_entropies = np.array([row["entropy"] for row in token_rows if row["success"]], dtype=np.float32)
    failure_token_entropies = np.array([row["entropy"] for row in token_rows if not row["success"]], dtype=np.float32)
    success_q90 = float(np.quantile(success_token_entropies, 0.9)) if len(success_token_entropies) else float("nan")
    failure_q90 = float(np.quantile(failure_token_entropies, 0.9)) if len(failure_token_entropies) else float("nan")

    success_high_entropy_boundary = [
        row for row in token_rows if row["success"] and (row["entropy"] >= success_q90)
    ]
    failure_high_entropy_boundary = [
        row for row in token_rows if (not row["success"]) and (row["entropy"] >= failure_q90)
    ]

    summary = {
        "checkpoint_path": checkpoint_path,
        "selected_tasks": selected_env_names,
        "experiment_name": experiment_name,
        "sampling_mode": sampling_mode,
        "policy_temperature": float(getattr(model.policy_prior, "temperature", float("nan"))),
        "policy_beam_size": int(getattr(model.policy_prior, "beam_size", -1)),
        "policy_top_p": float(getattr(model.policy_prior, "top_p", float("nan"))),
        "adaptive_enabled": int(adaptive_enabled),
        "entropy_threshold": float(entropy_threshold) if entropy_threshold is not None else float("nan"),
        "soft_top_n": int(soft_top_n) if soft_top_n is not None else -1,
        "soft_top_p": float(soft_top_p) if soft_top_p is not None else float("nan"),
        "candidate_strategy": candidate_strategy,
        "anchor_scale": float(anchor_scale) if anchor_scale is not None else 0.0,
        "persistence_window": int(persistence_window) if persistence_window is not None else 0,
        "delayed_commitment": int(delayed_commitment),
        "boundary_only": int(boundary_only),
        "trigger_only": int(trigger_only),
        "tgca_enabled": int(tgca_enabled),
        "tgca_alpha": float(tgca_alpha) if tgca_alpha is not None else 0.0,
        "tgca_obs_mix": float(tgca_obs_mix) if tgca_obs_mix is not None else 0.0,
        "tgca_time_decay": float(tgca_time_decay) if tgca_time_decay is not None else 0.0,
        "tgca_early_window": int(tgca_early_window) if tgca_early_window is not None else 0,
        "rollouts_per_task": int(cfg.rollout.rollouts_per_env),
        "action_horizon": action_horizon,
        "skill_block_size": len(token_positions),
        "success_rate_over_selected_tasks": float(np.mean([row["success"] for row in rollout_rows])),
        "success_boundary_entropy_mean": _mean_or_nan(success_boundary),
        "success_nonboundary_entropy_mean": _mean_or_nan(success_nonboundary),
        "failure_boundary_entropy_mean": _mean_or_nan(failure_boundary),
        "failure_nonboundary_entropy_mean": _mean_or_nan(failure_nonboundary),
        "success_boundary_argmax_fraction": _mean_or_nan([row["argmax_at_boundary"] for row in chunk_rows if row["success"]]),
        "failure_boundary_argmax_fraction": _mean_or_nan([row["argmax_at_boundary"] for row in chunk_rows if not row["success"]]),
        "success_entropy_spike_mean": _mean_or_nan([row["entropy_spike"] for row in chunk_rows if row["success"]]),
        "failure_entropy_spike_mean": _mean_or_nan([row["entropy_spike"] for row in chunk_rows if not row["success"]]),
        "success_high_entropy_boundary_fraction": _mean_or_nan([row["is_boundary"] for row in success_high_entropy_boundary]),
        "failure_high_entropy_boundary_fraction": _mean_or_nan([row["is_boundary"] for row in failure_high_entropy_boundary]),
        "success_boundary_jerk_mean": _mean_or_nan([row["chunk_action_jerk"] for row in chunk_rows if row["success"]]),
        "failure_boundary_jerk_mean": _mean_or_nan([row["chunk_action_jerk"] for row in chunk_rows if not row["success"]]),
        "soft_feedback_fraction": _mean_or_nan([row["soft_feedback"] for row in token_rows]),
        "soft_entry_fraction": _mean_or_nan([row["soft_entry"] for row in token_rows]),
        "anchor_injected_fraction": _mean_or_nan([row["anchor_injected"] for row in token_rows]),
        "forced_commit_fraction": _mean_or_nan([row["forced_commit"] for row in token_rows]),
        "tgca_gate_mean": _mean_or_nan([row["tgca_gate_mean"] for row in token_rows]),
        "expected_boundary_fraction_uniform": float(1.0 / len(token_positions)),
    }

    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(save_dir, "summary.txt"), "w") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")

    _plot_entropy_heatmap(
        success_heatmap,
        row_labels=task_order,
        col_labels=token_positions,
        title="Mean Token Entropy Heatmap (Successful Rollouts)",
        save_path=os.path.join(save_dir, "entropy_heatmap_success.png"),
    )
    _plot_entropy_heatmap(
        failure_heatmap,
        row_labels=task_order,
        col_labels=token_positions,
        title="Mean Token Entropy Heatmap (Failed Rollouts)",
        save_path=os.path.join(save_dir, "entropy_heatmap_failure.png"),
    )
    _plot_entropy_lines(
        success_means=success_line,
        failure_means=failure_line,
        save_path=os.path.join(save_dir, "entropy_profile_success_vs_failure.png"),
    )
    _plot_boundary_box(
        success_boundary=success_boundary,
        success_nonboundary=success_nonboundary,
        failure_boundary=failure_boundary,
        failure_nonboundary=failure_nonboundary,
        save_path=os.path.join(save_dir, "boundary_vs_nonboundary_entropy_boxplot.png"),
    )
    _plot_boundary_vs_jerk(
        chunk_rows=chunk_rows,
        save_path=os.path.join(save_dir, "boundary_entropy_vs_chunk_jerk.png"),
    )

    print("Saved diagnostics to:", save_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
