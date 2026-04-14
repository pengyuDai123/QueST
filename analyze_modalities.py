import json
import os
import random

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm

import quest.utils.tensor_utils as TensorUtils
import quest.utils.utils as utils


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _build_ablation_runs(cfg):
    ablation_cfg = getattr(cfg, "modality_ablation", None)
    if ablation_cfg is None or not ablation_cfg.enabled:
        return [("full", {"image_modalities": [], "lowdim_modalities": [], "ablate_task": False})]

    runs = []
    for name, run_cfg in ablation_cfg.runs.items():
        runs.append((
            name,
            {
                "image_modalities": list(run_cfg.image_modalities),
                "lowdim_modalities": list(run_cfg.lowdim_modalities),
                "ablate_task": bool(run_cfg.ablate_task),
            },
        ))
    return runs


def _reset_seed(seed):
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


def _get_analysis_dir(cfg):
    save_dir = os.path.join(
        cfg.output_prefix,
        "modality_analysis",
        cfg.task.suite_name,
        str(cfg.task.benchmark_name),
        cfg.algo.name,
        cfg.exp_name,
    )
    if cfg.variant_name is not None:
        save_dir = os.path.join(save_dir, cfg.variant_name)
    if cfg.seed != 10000:
        save_dir = os.path.join(save_dir, str(cfg.seed))
    save_dir = os.path.join(save_dir, f"stage_{cfg.stage}")
    return save_dir


def _resolve_checkpoint_path(cfg):
    if cfg.checkpoint_path is None:
        checkpoint_path, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        return utils.get_latest_checkpoint(checkpoint_path)
    return utils.get_latest_checkpoint(cfg.checkpoint_path)


def _prepare_batch(model, batch, device):
    batch = TensorUtils.clone(batch)
    batch = utils.map_tensor_to_device(batch, device)
    batch = model.preprocess_input(batch, train_mode=False)
    return batch


def _get_context(model, batch):
    if not hasattr(model, "get_context"):
        raise NotImplementedError("This analysis script currently expects a QueST-style model with get_context.")
    return model.get_context(batch, train_mode=False)


def _predict_actions_and_logits(model, batch, sampling: str):
    with torch.no_grad():
        gt_indices = model.autoencoder.get_indices(batch["actions"]).long()
        context = _get_context(model, batch)
        start_tokens = torch.ones(
            (context.shape[0], 1), device=model.device, dtype=torch.long
        ) * model.start_token
        teacher_forcing_inputs = torch.cat([start_tokens, gt_indices[:, :-1]], dim=1)
        logits = model.policy_prior(teacher_forcing_inputs, context)

        if sampling == "greedy":
            pred_indices = model.policy_prior.get_indices_greedy(context, model.codebook_size)
        elif sampling == "top_k":
            pred_indices = model.policy_prior.get_indices_top_k(context, model.codebook_size)
        else:
            raise ValueError(f"Unknown sampling mode: {sampling}")

        pred_actions = model.autoencoder.decode_actions(pred_indices)
    return pred_actions, logits, gt_indices, pred_indices


def _init_metric_accumulator(action_dim, action_len, token_len):
    return {
        "num_samples": 0,
        "action_len": int(action_len),
        "token_len": int(token_len),
        "action_dim": int(action_dim),
        "num_action_values": 0,
        "num_tokens": 0,
        "pred_abs_sum": 0.0,
        "pred_sq_sum": 0.0,
        "token_nll_sum": 0.0,
        "token_correct_sum": 0.0,
        "per_dim_abs_sum": np.zeros(action_dim, dtype=np.float64),
        "per_step_abs_sum": np.zeros(action_len, dtype=np.float64),
        "per_token_nll_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_correct_sum": np.zeros(token_len, dtype=np.float64),
        "shift_abs_sum": 0.0,
        "per_dim_shift_abs_sum": np.zeros(action_dim, dtype=np.float64),
        "per_step_shift_abs_sum": np.zeros(action_len, dtype=np.float64),
        "token_change_sum": 0.0,
        "per_token_change_sum": np.zeros(token_len, dtype=np.float64),
    }


def _finalize_metrics(acc):
    num_action_values = max(acc["num_action_values"], 1)
    num_samples = max(acc["num_samples"], 1)
    num_tokens = max(acc["num_tokens"], 1)
    per_dim_denom = max(acc["num_samples"] * acc["action_len"], 1)
    per_step_denom = max(acc["num_samples"] * acc["action_dim"], 1)
    metrics = {
        "num_samples": int(acc["num_samples"]),
        "pred_mae": acc["pred_abs_sum"] / num_action_values,
        "pred_mse": acc["pred_sq_sum"] / num_action_values,
        "token_nll": acc["token_nll_sum"] / num_tokens,
        "token_accuracy": acc["token_correct_sum"] / num_tokens,
        "per_dim_pred_mae": (acc["per_dim_abs_sum"] / per_dim_denom).tolist(),
        "per_step_pred_mae": (acc["per_step_abs_sum"] / per_step_denom).tolist(),
        "per_token_nll": (acc["per_token_nll_sum"] / num_samples).tolist(),
        "per_token_accuracy": (acc["per_token_correct_sum"] / num_samples).tolist(),
    }
    if acc["shift_abs_sum"] > 0:
        metrics["pred_shift_mae_vs_full"] = acc["shift_abs_sum"] / num_action_values
        metrics["per_dim_pred_shift_mae_vs_full"] = (
            acc["per_dim_shift_abs_sum"] / per_dim_denom
        ).tolist()
        metrics["per_step_pred_shift_mae_vs_full"] = (
            acc["per_step_shift_abs_sum"] / per_step_denom
        ).tolist()
        metrics["token_change_rate_vs_full"] = acc["token_change_sum"] / num_tokens
        metrics["per_token_change_rate_vs_full"] = (
            acc["per_token_change_sum"] / num_samples
        ).tolist()
    return metrics


def _add_relative_metrics(results):
    if "full" not in results["runs"]:
        return

    full_metrics = results["runs"]["full"]["metrics"]
    full_per_token_nll = np.array(full_metrics["per_token_nll"], dtype=np.float64)
    full_per_step_mae = np.array(full_metrics["per_step_pred_mae"], dtype=np.float64)

    for run_name, run_data in results["runs"].items():
        if run_name == "full":
            continue
        metrics = run_data["metrics"]
        metrics["per_token_nll_delta_vs_full"] = (
            np.array(metrics["per_token_nll"], dtype=np.float64) - full_per_token_nll
        ).tolist()
        metrics["per_step_pred_mae_delta_vs_full"] = (
            np.array(metrics["per_step_pred_mae"], dtype=np.float64) - full_per_step_mae
        ).tolist()


def _save_plots(results, save_dir):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib is not installed; skipping plots.")
        return

    run_names = list(results["runs"].keys())
    full_metrics = results["runs"]["full"]["metrics"]
    token_positions = np.arange(len(full_metrics["per_token_accuracy"]))
    action_steps = np.arange(len(full_metrics["per_step_pred_mae"]))

    plt.figure(figsize=(10, 6))
    for run_name in run_names:
        metrics = results["runs"][run_name]["metrics"]
        plt.plot(token_positions, metrics["per_token_accuracy"], marker="o", label=run_name)
    plt.xlabel("Skill Token Position")
    plt.ylabel("Teacher-Forcing Token Accuracy")
    plt.title("Token Accuracy by Position")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "token_accuracy_by_position.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    for run_name in run_names:
        metrics = results["runs"][run_name]["metrics"]
        plt.plot(token_positions, metrics["per_token_nll"], marker="o", label=run_name)
    plt.xlabel("Skill Token Position")
    plt.ylabel("Teacher-Forcing Token NLL")
    plt.title("Token NLL by Position")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "token_nll_by_position.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    for run_name in run_names:
        metrics = results["runs"][run_name]["metrics"]
        plt.plot(action_steps, metrics["per_step_pred_mae"], marker="o", label=run_name)
    plt.xlabel("Action Timestep")
    plt.ylabel("Action MAE")
    plt.title("Action MAE by Decoded Timestep")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "action_mae_by_timestep.png"), dpi=200)
    plt.close()

    ablated_runs = [name for name in run_names if name != "full"]
    if ablated_runs:
        plt.figure(figsize=(10, 6))
        for run_name in ablated_runs:
            metrics = results["runs"][run_name]["metrics"]
            plt.plot(
                token_positions,
                metrics["per_token_change_rate_vs_full"],
                marker="o",
                label=run_name,
            )
        plt.xlabel("Skill Token Position")
        plt.ylabel("Token Change Rate vs Full")
        plt.title("Greedy Token Change by Position")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "token_change_rate_vs_full.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(10, 6))
        for run_name in ablated_runs:
            metrics = results["runs"][run_name]["metrics"]
            plt.plot(
                action_steps,
                metrics["per_step_pred_shift_mae_vs_full"],
                marker="o",
                label=run_name,
            )
        plt.xlabel("Action Timestep")
        plt.ylabel("Action Shift MAE vs Full")
        plt.title("Action Shift by Decoded Timestep")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "action_shift_vs_full_by_timestep.png"), dpi=200)
        plt.close()


@hydra.main(config_path="config", config_name="analyze_modalities", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    device = cfg.device
    seed = cfg.seed
    _reset_seed(seed)

    checkpoint_path = _resolve_checkpoint_path(cfg)
    state_dict = utils.load_state(checkpoint_path)
    if "config" in state_dict:
        print("autoloading based on saved parameters")
        model = instantiate(state_dict["config"]["algo"]["policy"], shape_meta=cfg.task.shape_meta)
    else:
        model = instantiate(cfg.algo.policy, shape_meta=cfg.task.shape_meta)
    model.to(device)
    _sync_module_device(model, device)
    model.eval()
    model.load_state_dict(state_dict["model"])

    dataset = instantiate(cfg.task.dataset)
    model.preprocess_dataset(dataset, use_tqdm=cfg.analysis.use_tqdm)
    dataloader = instantiate(cfg.analysis_dataloader, dataset=dataset)

    save_dir = _get_analysis_dir(cfg)
    os.makedirs(save_dir, exist_ok=True)

    print("Saving to:", save_dir)
    print("Analyzing modality dependence...")

    run_names_and_cfgs = _build_ablation_runs(cfg)
    results = {
        "checkpoint_path": checkpoint_path,
        "sampling": cfg.analysis.sampling,
        "max_batches": cfg.analysis.max_batches,
        "runs": {},
    }

    for batch_idx, batch in enumerate(tqdm(dataloader, disable=not cfg.analysis.use_tqdm)):
        if cfg.analysis.max_batches is not None and batch_idx >= cfg.analysis.max_batches:
            break

        full_pred_actions = None
        full_pred_indices = None
        prepared_cache = {}
        per_run_outputs = {}

        for run_name, run_cfg in run_names_and_cfgs:
            if run_name not in results["runs"]:
                action_dim = batch["actions"].shape[-1]
                action_len = batch["actions"].shape[1]
                with torch.no_grad():
                    token_len = int(model.autoencoder.get_indices(
                        utils.map_tensor_to_device(TensorUtils.clone(batch), device)["actions"]
                    ).shape[1])
                results["runs"][run_name] = {
                    "modality_ablation": run_cfg,
                    "_acc": _init_metric_accumulator(action_dim, action_len, token_len),
                }

            model.clear_modality_ablation()
            model.set_modality_ablation(**run_cfg)
            prepared_batch = _prepare_batch(model, batch, device)
            prepared_cache[run_name] = prepared_batch
            pred_actions, logits, gt_indices, pred_indices = _predict_actions_and_logits(
                model, prepared_batch, cfg.analysis.sampling
            )
            per_run_outputs[run_name] = (pred_actions, logits, gt_indices, pred_indices)
            if run_name == "full":
                full_pred_actions = pred_actions
                full_pred_indices = pred_indices

        if full_pred_actions is None:
            raise ValueError("A `full` run is required for modality analysis.")

        for run_name, _ in run_names_and_cfgs:
            pred_actions, logits, gt_indices, pred_indices = per_run_outputs[run_name]
            gt_actions = prepared_cache[run_name]["actions"]
            acc = results["runs"][run_name]["_acc"]

            pred_error = pred_actions - gt_actions
            abs_error = pred_error.abs()
            sq_error = pred_error.square()

            batch_size = pred_actions.shape[0]
            acc["num_samples"] += batch_size
            acc["num_action_values"] += pred_actions.numel()
            acc["pred_abs_sum"] += abs_error.sum().item()
            acc["pred_sq_sum"] += sq_error.sum().item()
            acc["per_dim_abs_sum"] += abs_error.sum(dim=(0, 1)).cpu().numpy()
            acc["per_step_abs_sum"] += abs_error.sum(dim=(0, 2)).cpu().numpy()

            per_token_nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                gt_indices.reshape(-1),
                reduction="none",
            ).view(gt_indices.shape)
            token_correct = (torch.argmax(logits, dim=-1) == gt_indices)
            acc["num_tokens"] += gt_indices.numel()
            acc["token_nll_sum"] += per_token_nll.sum().item()
            acc["token_correct_sum"] += token_correct.sum().item()
            acc["per_token_nll_sum"] += per_token_nll.sum(dim=0).cpu().numpy()
            acc["per_token_correct_sum"] += token_correct.float().sum(dim=0).cpu().numpy()

            if run_name != "full":
                shift = (pred_actions - full_pred_actions).abs()
                acc["shift_abs_sum"] += shift.sum().item()
                acc["per_dim_shift_abs_sum"] += shift.sum(dim=(0, 1)).cpu().numpy()
                acc["per_step_shift_abs_sum"] += shift.sum(dim=(0, 2)).cpu().numpy()
                token_change = (pred_indices != full_pred_indices).float()
                acc["token_change_sum"] += token_change.sum().item()
                acc["per_token_change_sum"] += token_change.sum(dim=0).cpu().numpy()

    for run_name in list(results["runs"].keys()):
        acc = results["runs"][run_name].pop("_acc")
        results["runs"][run_name]["metrics"] = _finalize_metrics(acc)

    _add_relative_metrics(results)

    for run_name, run_data in results["runs"].items():
        metrics = run_data["metrics"]
        msg = (
            f"[info] run={run_name:>16s} | pred_mae={metrics['pred_mae']:.5f} "
            f"| token_nll={metrics['token_nll']:.5f} | token_acc={metrics['token_accuracy']:.4f}"
        )
        if "pred_shift_mae_vs_full" in metrics:
            msg += f" | shift_vs_full={metrics['pred_shift_mae_vs_full']:.5f}"
        print(msg)

    with open(os.path.join(save_dir, "data.json"), "w") as f:
        json.dump(results, f, indent=2)

    _save_plots(results, save_dir)


if __name__ == "__main__":
    main()
