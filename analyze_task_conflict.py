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


def _resolve_checkpoint_path(cfg):
    if cfg.checkpoint_path is None:
        checkpoint_path, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        return utils.get_latest_checkpoint(checkpoint_path)
    return utils.get_latest_checkpoint(cfg.checkpoint_path)


def _get_analysis_dir(cfg):
    save_dir = os.path.join(
        cfg.output_prefix,
        "task_conflict_analysis",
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


def _prepare_batch(model, batch, device):
    batch = TensorUtils.clone(batch)
    batch = utils.map_tensor_to_device(batch, device)
    batch = model.preprocess_input(batch, train_mode=False)
    return batch


def _get_context(model, batch):
    if not hasattr(model, "get_context"):
        raise NotImplementedError("This analysis script expects a QueST-style model with get_context.")
    return model.get_context(batch, train_mode=False)


def _predict_actions_logits_and_indices(model, batch, sampling: str):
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
    return pred_actions, logits, pred_indices


def _tensor_to_task_id(value):
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _build_task_pool(dataset):
    task_pool = {}
    subdatasets = getattr(dataset, "datasets", None)
    if subdatasets is not None:
        for subdataset in subdatasets:
            task_id = _tensor_to_task_id(subdataset.task_id)
            entry = {"task_id": task_id}
            if hasattr(subdataset, "task_emb"):
                task_emb = subdataset.task_emb
                if not isinstance(task_emb, torch.Tensor):
                    task_emb = torch.as_tensor(task_emb)
                entry["task_emb"] = task_emb.detach().clone().float().cpu()
            task_pool[task_id] = entry
        return task_pool
    raise ValueError("Dataset does not expose per-task metadata required for task conflict analysis.")


def _replace_task_condition(batch, task_entry):
    swapped = TensorUtils.clone(batch)
    target_task_id = int(task_entry["task_id"])
    swapped["task_id"] = torch.full_like(swapped["task_id"], target_task_id)
    if "task_emb" in swapped and "task_emb" in task_entry:
        task_emb = task_entry["task_emb"].to(swapped["task_emb"].device, dtype=swapped["task_emb"].dtype)
        if task_emb.dim() == 1:
            task_emb = task_emb.unsqueeze(0)
        swapped["task_emb"] = task_emb.expand(swapped["task_emb"].shape[0], -1).clone()
    return swapped


def _init_global_acc(action_len, token_len):
    return {
        "num_samples": 0,
        "action_len": int(action_len),
        "token_len": int(token_len),
        "action_shift_abs_sum": 0.0,
        "action_shift_abs_sum_per_step": np.zeros(action_len, dtype=np.float64),
        "token_change_sum": 0.0,
        "token_change_sum_per_pos": np.zeros(token_len, dtype=np.float64),
        "logit_kl_sum": 0.0,
        "logit_kl_sum_per_pos": np.zeros(token_len, dtype=np.float64),
    }


def _update_conflict_acc(acc, true_actions, swapped_actions, true_indices, swapped_indices, true_logits, swapped_logits):
    batch_size, action_len, action_dim = true_actions.shape
    token_len = true_indices.shape[1]

    action_shift = (swapped_actions - true_actions).abs()
    token_change = (swapped_indices != true_indices).float()
    true_log_probs = F.log_softmax(true_logits, dim=-1)
    swapped_log_probs = F.log_softmax(swapped_logits, dim=-1)
    true_probs = true_log_probs.exp()
    logit_kl = torch.sum(true_probs * (true_log_probs - swapped_log_probs), dim=-1)

    acc["num_samples"] += batch_size
    acc["action_shift_abs_sum"] += action_shift.sum().item()
    acc["action_shift_abs_sum_per_step"] += action_shift.sum(dim=(0, 2)).cpu().numpy()
    acc["token_change_sum"] += token_change.sum().item()
    acc["token_change_sum_per_pos"] += token_change.sum(dim=0).cpu().numpy()
    acc["logit_kl_sum"] += logit_kl.sum().item()
    acc["logit_kl_sum_per_pos"] += logit_kl.sum(dim=0).cpu().numpy()


def _finalize_conflict_acc(acc, action_dim):
    num_samples = max(acc["num_samples"], 1)
    action_denom = max(num_samples * acc["action_len"] * action_dim, 1)
    action_step_denom = max(num_samples * action_dim, 1)
    token_denom = max(num_samples * acc["token_len"], 1)
    metrics = {
        "num_samples": int(acc["num_samples"]),
        "action_shift_mae": acc["action_shift_abs_sum"] / action_denom,
        "per_step_action_shift_mae": (
            acc["action_shift_abs_sum_per_step"] / action_step_denom
        ).tolist(),
        "token_change_rate": acc["token_change_sum"] / token_denom,
        "per_token_change_rate": (
            acc["token_change_sum_per_pos"] / num_samples
        ).tolist(),
        "logit_kl": acc["logit_kl_sum"] / token_denom,
        "per_token_logit_kl": (
            acc["logit_kl_sum_per_pos"] / num_samples
        ).tolist(),
    }
    return metrics


def _save_plots(results, save_dir):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib is not installed; skipping plots.")
        return

    global_metrics = results["global"]["metrics"]
    token_positions = np.arange(len(global_metrics["per_token_change_rate"]))
    action_steps = np.arange(len(global_metrics["per_step_action_shift_mae"]))

    plt.figure(figsize=(10, 6))
    plt.plot(token_positions, global_metrics["per_token_change_rate"], marker="o")
    plt.xlabel("Skill Token Position")
    plt.ylabel("Task-Swap Token Change Rate")
    plt.title("Token Sensitivity to Task Replacement")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "task_swap_token_change_by_position.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(action_steps, global_metrics["per_step_action_shift_mae"], marker="o")
    plt.xlabel("Action Timestep")
    plt.ylabel("Task-Swap Action Shift MAE")
    plt.title("Action Sensitivity to Task Replacement")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "task_swap_action_shift_by_timestep.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(token_positions, global_metrics["per_token_logit_kl"], marker="o")
    plt.xlabel("Skill Token Position")
    plt.ylabel("KL(True Task || Swapped Task)")
    plt.title("Logit Distribution Shift Under Task Replacement")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "task_swap_logit_kl_by_position.png"), dpi=200)
    plt.close()

    task_ids = results["task_ids"]
    matrix_shape = (len(task_ids), len(task_ids))
    action_shift_matrix = np.full(matrix_shape, np.nan, dtype=np.float64)
    token_change_matrix = np.full(matrix_shape, np.nan, dtype=np.float64)

    task_to_index = {task_id: idx for idx, task_id in enumerate(task_ids)}
    for source_task_id, targets in results["pairwise"].items():
        for target_task_id, metrics in targets.items():
            row = task_to_index[int(source_task_id)]
            col = task_to_index[int(target_task_id)]
            action_shift_matrix[row, col] = metrics["action_shift_mae"]
            token_change_matrix[row, col] = metrics["token_change_rate"]

    def _save_heatmap(matrix, title, filename, colorbar_label):
        plt.figure(figsize=(8, 7))
        plt.imshow(matrix, interpolation="nearest", cmap="viridis")
        plt.xticks(range(len(task_ids)), task_ids)
        plt.yticks(range(len(task_ids)), task_ids)
        plt.xlabel("Target Task ID")
        plt.ylabel("Source Task ID")
        plt.title(title)
        cbar = plt.colorbar()
        cbar.set_label(colorbar_label)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, filename), dpi=200)
        plt.close()

    _save_heatmap(
        action_shift_matrix,
        "Pairwise Task-Swap Action Shift",
        "task_swap_action_shift_matrix.png",
        "Action Shift MAE",
    )
    _save_heatmap(
        token_change_matrix,
        "Pairwise Task-Swap Token Change",
        "task_swap_token_change_matrix.png",
        "Token Change Rate",
    )


@hydra.main(config_path="config", config_name="analyze_task_conflict", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    device = cfg.device
    _reset_seed(cfg.seed)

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
    model.clear_modality_ablation()

    dataset = instantiate(cfg.task.dataset)
    task_pool = _build_task_pool(dataset)
    task_ids = sorted(task_pool.keys())
    model.preprocess_dataset(dataset, use_tqdm=cfg.analysis.use_tqdm)
    dataloader = instantiate(cfg.analysis_dataloader, dataset=dataset)

    save_dir = _get_analysis_dir(cfg)
    os.makedirs(save_dir, exist_ok=True)
    print("Saving to:", save_dir)
    print("Analyzing task conflict...")

    global_acc = None
    pairwise_acc = {}

    for batch_idx, batch in enumerate(tqdm(dataloader, disable=not cfg.analysis.use_tqdm)):
        if cfg.analysis.max_batches is not None and batch_idx >= cfg.analysis.max_batches:
            break

        prepared_batch = _prepare_batch(model, batch, device)
        batch_size = prepared_batch["actions"].shape[0]
        if cfg.analysis.samples_per_batch is not None and batch_size > cfg.analysis.samples_per_batch:
            for key, value in prepared_batch.items():
                if isinstance(value, dict):
                    for nested_key, nested_value in value.items():
                        value[nested_key] = nested_value[: cfg.analysis.samples_per_batch]
                else:
                    prepared_batch[key] = value[: cfg.analysis.samples_per_batch]

        true_actions, true_logits, true_indices = None, None, None
        with torch.no_grad():
            true_actions, true_logits, true_indices = _predict_actions_logits_and_indices(
                model, prepared_batch, cfg.analysis.sampling
            )

        if global_acc is None:
            global_acc = _init_global_acc(
                action_len=true_actions.shape[1],
                token_len=true_indices.shape[1],
            )

        original_task_ids = prepared_batch["task_id"].detach().cpu().numpy().astype(np.int64)
        candidate_task_ids = task_ids
        if cfg.analysis.max_swap_tasks is not None:
            candidate_task_ids = candidate_task_ids[: cfg.analysis.max_swap_tasks]

        for target_task_id in candidate_task_ids:
            valid_mask = original_task_ids != int(target_task_id)
            if not np.any(valid_mask):
                continue

            swapped_batch = _replace_task_condition(prepared_batch, task_pool[int(target_task_id)])
            swapped_actions, swapped_logits, swapped_indices = _predict_actions_logits_and_indices(
                model, swapped_batch, cfg.analysis.sampling
            )

            valid_mask_tensor = torch.as_tensor(valid_mask, device=device, dtype=torch.bool)
            _update_conflict_acc(
                global_acc,
                true_actions[valid_mask_tensor],
                swapped_actions[valid_mask_tensor],
                true_indices[valid_mask_tensor],
                swapped_indices[valid_mask_tensor],
                true_logits[valid_mask_tensor],
                swapped_logits[valid_mask_tensor],
            )

            for source_task_id in np.unique(original_task_ids[valid_mask]):
                pair_key = (int(source_task_id), int(target_task_id))
                if pair_key not in pairwise_acc:
                    pairwise_acc[pair_key] = _init_global_acc(
                        action_len=true_actions.shape[1],
                        token_len=true_indices.shape[1],
                    )
                pair_mask = (original_task_ids == int(source_task_id)) & valid_mask
                pair_mask_tensor = torch.as_tensor(pair_mask, device=device, dtype=torch.bool)
                _update_conflict_acc(
                    pairwise_acc[pair_key],
                    true_actions[pair_mask_tensor],
                    swapped_actions[pair_mask_tensor],
                    true_indices[pair_mask_tensor],
                    swapped_indices[pair_mask_tensor],
                    true_logits[pair_mask_tensor],
                    swapped_logits[pair_mask_tensor],
                )

    if global_acc is None:
        raise ValueError("No batches were processed in task conflict analysis.")

    action_dim = int(cfg.task.shape_meta.action_dim)
    results = {
        "checkpoint_path": checkpoint_path,
        "sampling": cfg.analysis.sampling,
        "max_batches": cfg.analysis.max_batches,
        "samples_per_batch": cfg.analysis.samples_per_batch,
        "task_ids": task_ids,
        "global": {
            "metrics": _finalize_conflict_acc(global_acc, action_dim),
        },
        "pairwise": {},
    }

    for (source_task_id, target_task_id), acc in pairwise_acc.items():
        results["pairwise"].setdefault(str(source_task_id), {})
        results["pairwise"][str(source_task_id)][str(target_task_id)] = _finalize_conflict_acc(
            acc, action_dim
        )

    metrics = results["global"]["metrics"]
    print(
        "[info] task_conflict"
        f" | action_shift_mae={metrics['action_shift_mae']:.5f}"
        f" | token_change_rate={metrics['token_change_rate']:.4f}"
        f" | logit_kl={metrics['logit_kl']:.5f}"
    )

    with open(os.path.join(save_dir, "data.json"), "w") as f:
        json.dump(results, f, indent=2)

    _save_plots(results, save_dir)


if __name__ == "__main__":
    main()
