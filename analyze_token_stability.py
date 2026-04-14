import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset
from tqdm import tqdm

import quest.utils.tensor_utils as TensorUtils
import quest.utils.utils as utils


OmegaConf.register_new_resolver("eval", eval, replace=True)


def _reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_module_device(module, device: str) -> None:
    if hasattr(module, "device"):
        try:
            module.device = device
        except (AttributeError, TypeError):
            pass
    for child in module.children():
        _sync_module_device(child, device)


def _resolve_checkpoint_path(cfg) -> str:
    if cfg.checkpoint_path is None:
        checkpoint_path, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        return utils.get_latest_checkpoint(checkpoint_path)
    return utils.get_latest_checkpoint(cfg.checkpoint_path)


def _get_analysis_dir(cfg, stage: Optional[int] = None) -> str:
    save_dir = os.path.join(
        cfg.output_prefix,
        "token_stability_analysis",
        cfg.task.suite_name,
        str(cfg.task.benchmark_name),
        cfg.algo.name,
        cfg.exp_name,
    )
    if cfg.variant_name is not None:
        save_dir = os.path.join(save_dir, cfg.variant_name)
    if cfg.seed != 10000:
        save_dir = os.path.join(save_dir, str(cfg.seed))
    stage = cfg.stage if stage is None else stage
    save_dir = os.path.join(save_dir, f"stage_{stage}")
    return save_dir


def _prepare_batch(model, batch, device: str):
    batch = TensorUtils.clone(batch)
    batch = utils.map_tensor_to_device(batch, device)
    batch = model.preprocess_input(batch, train_mode=False)
    return batch


def _load_state_dict_filtered(model, loaded_state_dict: Dict[str, Any], ignore_prefixes: Tuple[str, ...]):
    current_model_dict = model.state_dict()
    new_state_dict = {}
    loaded_count = 0
    ignored_count = 0

    for key, current_value in current_model_dict.items():
        if any(key.startswith(prefix) for prefix in ignore_prefixes):
            new_state_dict[key] = current_value
            ignored_count += 1
            continue
        if key in loaded_state_dict and hasattr(loaded_state_dict[key], "size") and loaded_state_dict[key].size() == current_value.size():
            new_state_dict[key] = loaded_state_dict[key]
            loaded_count += 1
        elif key in loaded_state_dict and not hasattr(loaded_state_dict[key], "size"):
            new_state_dict[key] = loaded_state_dict[key]
            loaded_count += 1
        else:
            new_state_dict[key] = current_value

    model.load_state_dict(new_state_dict)
    return loaded_count, ignored_count


def _get_context(model, batch):
    if not hasattr(model, "get_context"):
        raise NotImplementedError(
            "This analysis expects a QueST-style model with `get_context` for prior diagnostics."
        )
    return model.get_context(batch, train_mode=False)


def _get_fsq_levels(autoencoder) -> List[int]:
    if hasattr(autoencoder, "quantizer_levels") and autoencoder.quantizer_levels is not None:
        return [int(x) for x in autoencoder.quantizer_levels]
    if getattr(autoencoder, "vq_type", None) == "fsq":
        if hasattr(autoencoder.vq, "_levels"):
            return [int(x) for x in autoencoder.vq._levels.tolist()]
        if hasattr(autoencoder.vq, "levels"):
            levels = autoencoder.vq.levels
            if torch.is_tensor(levels):
                return [int(x) for x in levels.tolist()]
            return [int(x) for x in levels]
    raise NotImplementedError("The current ablations expect an FSQ-style autoencoder with discrete levels.")


def _get_scheme_targets(autoencoder, cfg) -> Dict[str, List[int]]:
    base_levels = _get_fsq_levels(autoencoder)
    schemes = {"identity": base_levels}
    if not cfg.analysis.ablations.enabled:
        return schemes

    for name, values in cfg.analysis.ablations.coarsen_schemes.items():
        target_levels = [int(v) for v in values]
        if len(target_levels) != len(base_levels):
            raise ValueError(
                f"Coarsen scheme `{name}` has {len(target_levels)} dims, expected {len(base_levels)}."
            )
        validated = []
        for target, base in zip(target_levels, base_levels):
            if target < 1 or target > base:
                raise ValueError(
                    f"Invalid target level count {target} for base level size {base} in scheme `{name}`."
                )
            validated.append(target)
        schemes[name] = validated
    return schemes


def _compute_basis(levels: List[int], device: torch.device) -> torch.Tensor:
    basis = [1]
    for level in levels[:-1]:
        basis.append(basis[-1] * int(level))
    return torch.tensor(basis, device=device, dtype=torch.long)


def _coarsen_level_indices(
    level_indices: torch.Tensor,
    original_levels: List[int],
    target_levels: List[int],
) -> Dict[str, torch.Tensor]:
    device = level_indices.device
    original_levels_t = torch.tensor(original_levels, device=device, dtype=torch.long)
    target_levels_t = torch.tensor(target_levels, device=device, dtype=torch.long)

    coarse_group_levels = []
    coarse_rep_levels = []
    for dim, (orig_level, target_level) in enumerate(zip(original_levels, target_levels)):
        values = level_indices[..., dim].long()
        if target_level == orig_level:
            coarse_group = values
            coarse_rep = values
        else:
            coarse_group = torch.div(values * target_level, orig_level, rounding_mode="floor")
            coarse_group = torch.clamp(coarse_group, max=target_level - 1)
            coarse_rep = torch.round(
                ((coarse_group.float() + 0.5) * orig_level / target_level) - 0.5
            ).long()
            coarse_rep = torch.clamp(coarse_rep, min=0, max=orig_level - 1)
        coarse_group_levels.append(coarse_group)
        coarse_rep_levels.append(coarse_rep)

    coarse_group_levels = torch.stack(coarse_group_levels, dim=-1)
    coarse_rep_levels = torch.stack(coarse_rep_levels, dim=-1)

    original_basis = _compute_basis(original_levels, device=device)
    target_basis = _compute_basis(target_levels, device=device)
    representative_packed = (coarse_rep_levels * original_basis).sum(dim=-1).long()
    group_indices = (coarse_group_levels * target_basis).sum(dim=-1).long()

    return {
        "group_levels": coarse_group_levels,
        "rep_levels": coarse_rep_levels,
        "group_indices": group_indices,
        "representative_packed": representative_packed,
        "effective_codebook_size": int(np.prod(target_levels)),
    }


def _decode_indices(model, packed_indices: torch.Tensor, batch_size: int) -> torch.Tensor:
    decoded = []
    with torch.no_grad():
        for start in range(0, packed_indices.shape[0], batch_size):
            batch = packed_indices[start : start + batch_size]
            decoded.append(model.autoencoder.decode_actions(batch))
    return torch.cat(decoded, dim=0)


def _decode_model_actions(model, indices: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
    if hasattr(model, "decode_indices_to_actions"):
        return model.decode_indices_to_actions(indices, context=context)
    return model.autoencoder.decode_actions(indices)


def _build_group_prob_matrix(
    autoencoder,
    target_levels: List[int],
    device: torch.device,
    max_vocab_size: Optional[int] = None,
) -> torch.Tensor:
    fine_vocab_size = autoencoder.vq.codebook_size if autoencoder.vq_type == "fsq" else max_vocab_size
    if max_vocab_size is not None:
        fine_vocab_size = min(int(fine_vocab_size), int(max_vocab_size))
    fine_indices = torch.arange(fine_vocab_size, device=device, dtype=torch.long)
    fine_level_indices = _indices_to_level_indices(autoencoder, fine_indices)
    original_levels = _get_fsq_levels(autoencoder)
    coarse = _coarsen_level_indices(fine_level_indices, original_levels, target_levels)
    coarse_group_indices = coarse["group_indices"]
    num_groups = int(np.prod(target_levels))
    matrix = F.one_hot(coarse_group_indices, num_classes=num_groups).float()
    return matrix


def _predict_actions_and_logits(model, batch, sampling: str):
    with torch.no_grad():
        gt_indices = model.autoencoder.get_indices(batch["actions"]).long()
        context = _get_context(model, batch)
        oracle_actions = _decode_model_actions(model, gt_indices, context=context)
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

        pred_actions = _decode_model_actions(model, pred_indices, context=context)

    return oracle_actions, pred_actions, logits, gt_indices, pred_indices, context


def _teacher_forcing_nll(model, logits, gt_indices: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "prior_nll"):
        return model.prior_nll(logits, gt_indices, reduction="none")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        gt_indices.reshape(-1),
        reduction="none",
    ).view(gt_indices.shape)


def _teacher_forcing_pred_indices(model, logits) -> torch.Tensor:
    if hasattr(model, "prior_greedy_indices_from_logits"):
        return model.prior_greedy_indices_from_logits(logits)
    return torch.argmax(logits, dim=-1)


def _packed_probs_from_logits(model, logits) -> torch.Tensor:
    if hasattr(model, "prior_packed_probs"):
        return model.prior_packed_probs(logits)
    return torch.softmax(logits[:, :, : model.codebook_size], dim=-1)


def _unwrap_sequence_datasets(dataset) -> List[Dict[str, Any]]:
    datasets = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    infos = []
    for task_index, wrapped_dataset in enumerate(datasets):
        sequence_dataset = getattr(wrapped_dataset, "sequence_dataset", wrapped_dataset)
        infos.append(
            {
                "task_index": task_index,
                "wrapped_dataset": wrapped_dataset,
                "sequence_dataset": sequence_dataset,
                "task_id": getattr(wrapped_dataset, "task_id", None),
            }
        )
    return infos


def _select_demo(dataset_infos: List[Dict[str, Any]], cfg) -> Dict[str, Any]:
    barcode_cfg = cfg.analysis.barcode
    candidates = []
    for info in dataset_infos:
        if barcode_cfg.task_index is not None and info["task_index"] != barcode_cfg.task_index:
            continue
        sequence_dataset = info["sequence_dataset"]
        for demo_index, demo_id in enumerate(sequence_dataset.demos):
            if barcode_cfg.demo_index is not None and demo_index != barcode_cfg.demo_index:
                continue
            candidates.append(
                {
                    **info,
                    "demo_index": demo_index,
                    "demo_id": demo_id,
                    "demo_length": int(sequence_dataset._demo_id_to_demo_length[demo_id]),
                }
            )

    if not candidates:
        raise ValueError("No demonstrations matched the requested task_index/demo_index selection.")

    if barcode_cfg.select_longest_demo:
        candidates.sort(key=lambda item: item["demo_length"], reverse=True)
        return candidates[0]
    return candidates[0]


def _get_demo_actions(sequence_dataset, demo_id: str) -> np.ndarray:
    actions = sequence_dataset.get_dataset_for_ep(demo_id, "actions")
    if not isinstance(actions, np.ndarray):
        actions = actions[()]
    return np.asarray(actions, dtype=np.float32)


def _build_padded_windows(
    actions: np.ndarray,
    seq_len: int,
    stride: int,
    max_windows: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    starts = np.arange(0, len(actions), stride, dtype=np.int64)
    if max_windows is not None:
        starts = starts[:max_windows]

    last_action = actions[-1:]
    windows = []
    for start in starts:
        chunk = actions[start : start + seq_len]
        if chunk.shape[0] < seq_len:
            pad = np.repeat(last_action, seq_len - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        windows.append(chunk)

    if len(windows) == 0:
        raise ValueError("No windows were generated from the selected demonstration.")

    return np.stack(windows, axis=0), starts


def _indices_to_level_indices(autoencoder, indices: torch.Tensor) -> torch.Tensor:
    if autoencoder.vq_type == "fsq" and hasattr(autoencoder.vq, "indices_to_level_indices"):
        return autoencoder.vq.indices_to_level_indices(indices)
    if hasattr(autoencoder, "indices_to_level_indices"):
        return autoencoder.indices_to_level_indices(indices)
    if indices.ndim == 2:
        return indices.unsqueeze(-1)
    return indices


def _run_autoencoder_over_windows(model, windows: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    windows_tensor = torch.from_numpy(windows)
    packed_indices = []
    decoded_actions = []

    with torch.no_grad():
        for start in range(0, windows_tensor.shape[0], batch_size):
            batch = windows_tensor[start : start + batch_size].to(model.device)
            batch_indices = model.autoencoder.get_indices(batch).long()
            batch_decoded = model.autoencoder.decode_actions(batch_indices)
            packed_indices.append(batch_indices.cpu())
            decoded_actions.append(batch_decoded.cpu())

    packed_indices = torch.cat(packed_indices, dim=0).numpy()
    decoded_actions = torch.cat(decoded_actions, dim=0).numpy()
    return packed_indices, decoded_actions


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2 or y.size < 2:
        return None
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _binned_curve(x: np.ndarray, y: np.ndarray, num_bins: int) -> Dict[str, List[float]]:
    if x.size == 0:
        return {"x_mean": [], "y_mean": [], "count": []}

    order = np.argsort(x)
    bins = np.array_split(order, min(num_bins, len(order)))
    x_mean, y_mean, count = [], [], []
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        x_mean.append(float(x[bin_indices].mean()))
        y_mean.append(float(y[bin_indices].mean()))
        count.append(int(len(bin_indices)))
    return {"x_mean": x_mean, "y_mean": y_mean, "count": count}


def _compute_barcode_metrics(
    packed_indices: np.ndarray,
    level_indices: np.ndarray,
    windows: np.ndarray,
    decoded_actions: np.ndarray,
) -> Dict[str, Any]:
    oracle_recon_abs = np.abs(decoded_actions - windows)
    oracle_recon_sq = np.square(decoded_actions - windows)

    metrics: Dict[str, Any] = {
        "num_windows": int(windows.shape[0]),
        "action_chunk_len": int(windows.shape[1]),
        "action_dim": int(windows.shape[2]),
        "token_len": int(packed_indices.shape[1]),
        "num_level_dims": int(level_indices.shape[2]),
        "oracle_recon_mae": float(oracle_recon_abs.mean()),
        "oracle_recon_mse": float(oracle_recon_sq.mean()),
    }

    if windows.shape[0] < 2:
        metrics["adjacent"] = None
        return metrics

    action_delta = windows[1:] - windows[:-1]
    decoded_delta = decoded_actions[1:] - decoded_actions[:-1]
    packed_flip = (packed_indices[1:] != packed_indices[:-1]).astype(np.float32)
    level_flip = (level_indices[1:] != level_indices[:-1]).astype(np.float32)

    adjacent_action_mae = np.mean(np.abs(action_delta), axis=(1, 2))
    adjacent_action_rmse = np.sqrt(np.mean(np.square(action_delta), axis=(1, 2)))
    adjacent_decoded_mae = np.mean(np.abs(decoded_delta), axis=(1, 2))
    adjacent_packed_flip_rate = np.mean(packed_flip, axis=1)
    adjacent_level_flip_rate = np.mean(level_flip, axis=(1, 2))

    percentiles = [10, 25, 50]
    smooth_subsets = {}
    for percentile in percentiles:
        threshold = float(np.percentile(adjacent_action_mae, percentile))
        mask = adjacent_action_mae <= threshold
        if not np.any(mask):
            continue
        smooth_subsets[f"lowest_{percentile}pct_action_mae"] = {
            "threshold": threshold,
            "num_pairs": int(mask.sum()),
            "mean_action_mae": float(adjacent_action_mae[mask].mean()),
            "mean_packed_flip_rate": float(adjacent_packed_flip_rate[mask].mean()),
            "mean_level_flip_rate": float(adjacent_level_flip_rate[mask].mean()),
            "mean_decoded_action_mae": float(adjacent_decoded_mae[mask].mean()),
        }

    metrics["adjacent"] = {
        "num_pairs": int(adjacent_action_mae.shape[0]),
        "mean_action_mae": float(adjacent_action_mae.mean()),
        "mean_action_rmse": float(adjacent_action_rmse.mean()),
        "mean_decoded_action_mae": float(adjacent_decoded_mae.mean()),
        "mean_packed_flip_rate": float(adjacent_packed_flip_rate.mean()),
        "mean_level_flip_rate": float(adjacent_level_flip_rate.mean()),
        "action_mae_to_packed_flip_corr": _safe_corrcoef(adjacent_action_mae, adjacent_packed_flip_rate),
        "action_mae_to_level_flip_corr": _safe_corrcoef(adjacent_action_mae, adjacent_level_flip_rate),
        "per_token_packed_flip_rate": packed_flip.mean(axis=0).tolist(),
        "per_token_level_flip_rate": level_flip.mean(axis=0).tolist(),
        "binned_action_vs_packed_flip": _binned_curve(
            adjacent_action_mae, adjacent_packed_flip_rate, num_bins=12
        ),
        "binned_action_vs_level_flip": _binned_curve(
            adjacent_action_mae, adjacent_level_flip_rate, num_bins=12
        ),
        "binned_action_vs_decoded_mae": _binned_curve(
            adjacent_action_mae, adjacent_decoded_mae, num_bins=12
        ),
        "smooth_subsets": smooth_subsets,
    }
    return metrics


def _compute_barcode_coarsen_metrics(
    model,
    windows: np.ndarray,
    level_indices: np.ndarray,
    schemes: Dict[str, List[int]],
    batch_size: int,
) -> Dict[str, Any]:
    if len(schemes) <= 1:
        return {}

    original_levels = _get_fsq_levels(model.autoencoder)
    results: Dict[str, Any] = {}
    level_tensor = torch.from_numpy(level_indices).to(model.device)
    for scheme_name, target_levels in schemes.items():
        if scheme_name == "identity":
            continue
        coarse = _coarsen_level_indices(level_tensor, original_levels, target_levels)
        coarse_packed = coarse["representative_packed"]
        coarse_decoded = _decode_indices(model, coarse_packed, batch_size=batch_size).cpu().numpy()
        metrics = _compute_barcode_metrics(
            packed_indices=coarse_packed.cpu().numpy(),
            level_indices=coarse["rep_levels"].cpu().numpy(),
            windows=windows,
            decoded_actions=coarse_decoded,
        )
        results[scheme_name] = {
            "target_levels": target_levels,
            "effective_codebook_size": coarse["effective_codebook_size"],
            "metrics": metrics,
        }
    return results


def _init_prior_accumulator(action_dim: int, action_len: int, token_len: int, level_dims: int) -> Dict[str, Any]:
    return {
        "num_samples": 0,
        "num_action_values": 0,
        "num_tokens": 0,
        "num_levels": 0,
        "oracle_abs_sum": 0.0,
        "oracle_sq_sum": 0.0,
        "prior_abs_sum": 0.0,
        "prior_sq_sum": 0.0,
        "prior_vs_oracle_abs_sum": 0.0,
        "teacher_forcing_nll_sum": 0.0,
        "teacher_forcing_token_correct_sum": 0.0,
        "autoregressive_token_match_sum": 0.0,
        "autoregressive_level_match_sum": 0.0,
        "per_token_teacher_forcing_nll_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_teacher_forcing_acc_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_autoregressive_match_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_autoregressive_level_match_sum": np.zeros(token_len, dtype=np.float64),
        "teacher_forcing_level_hamming_hist": np.zeros(level_dims + 1, dtype=np.float64),
        "autoregressive_level_hamming_hist": np.zeros(level_dims + 1, dtype=np.float64),
        "action_dim": int(action_dim),
        "action_len": int(action_len),
        "token_len": int(token_len),
        "level_dims": int(level_dims),
    }


def _init_coarse_prior_accumulator(action_len: int, token_len: int) -> Dict[str, Any]:
    return {
        "num_samples": 0,
        "num_action_values": 0,
        "num_tokens": 0,
        "oracle_abs_sum": 0.0,
        "prior_abs_sum": 0.0,
        "prior_vs_oracle_abs_sum": 0.0,
        "teacher_forcing_group_nll_sum": 0.0,
        "teacher_forcing_group_acc_sum": 0.0,
        "autoregressive_group_match_sum": 0.0,
        "per_token_group_nll_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_group_acc_sum": np.zeros(token_len, dtype=np.float64),
        "per_token_group_match_sum": np.zeros(token_len, dtype=np.float64),
        "action_len": int(action_len),
        "token_len": int(token_len),
    }


def _finalize_prior_metrics(acc: Dict[str, Any]) -> Dict[str, Any]:
    num_action_values = max(acc["num_action_values"], 1)
    num_tokens = max(acc["num_tokens"], 1)
    num_levels = max(acc["num_levels"], 1)
    num_samples = max(acc["num_samples"], 1)

    oracle_mae = acc["oracle_abs_sum"] / num_action_values
    prior_mae = acc["prior_abs_sum"] / num_action_values

    return {
        "num_samples": int(acc["num_samples"]),
        "oracle_action_mae": oracle_mae,
        "oracle_action_mse": acc["oracle_sq_sum"] / num_action_values,
        "prior_action_mae": prior_mae,
        "prior_action_mse": acc["prior_sq_sum"] / num_action_values,
        "prior_minus_oracle_mae_gap": prior_mae - oracle_mae,
        "prior_vs_oracle_action_mae": acc["prior_vs_oracle_abs_sum"] / num_action_values,
        "teacher_forcing_token_nll": acc["teacher_forcing_nll_sum"] / num_tokens,
        "teacher_forcing_token_accuracy": acc["teacher_forcing_token_correct_sum"] / num_tokens,
        "autoregressive_token_match_rate": acc["autoregressive_token_match_sum"] / num_tokens,
        "autoregressive_level_match_rate": acc["autoregressive_level_match_sum"] / num_levels,
        "per_token_teacher_forcing_nll": (
            acc["per_token_teacher_forcing_nll_sum"] / num_samples
        ).tolist(),
        "per_token_teacher_forcing_accuracy": (
            acc["per_token_teacher_forcing_acc_sum"] / num_samples
        ).tolist(),
        "per_token_autoregressive_match_rate": (
            acc["per_token_autoregressive_match_sum"] / num_samples
        ).tolist(),
        "per_token_autoregressive_level_match_rate": (
            acc["per_token_autoregressive_level_match_sum"] / num_samples
        ).tolist(),
        "teacher_forcing_level_hamming_hist": (
            acc["teacher_forcing_level_hamming_hist"] / num_tokens
        ).tolist(),
        "autoregressive_level_hamming_hist": (
            acc["autoregressive_level_hamming_hist"] / num_tokens
        ).tolist(),
    }


def _finalize_coarse_prior_metrics(acc: Dict[str, Any]) -> Dict[str, Any]:
    num_action_values = max(acc["num_action_values"], 1)
    num_tokens = max(acc["num_tokens"], 1)
    num_samples = max(acc["num_samples"], 1)
    oracle_mae = acc["oracle_abs_sum"] / num_action_values
    prior_mae = acc["prior_abs_sum"] / num_action_values
    return {
        "num_samples": int(acc["num_samples"]),
        "oracle_action_mae": oracle_mae,
        "prior_action_mae": prior_mae,
        "prior_minus_oracle_mae_gap": prior_mae - oracle_mae,
        "prior_vs_oracle_action_mae": acc["prior_vs_oracle_abs_sum"] / num_action_values,
        "teacher_forcing_group_nll": acc["teacher_forcing_group_nll_sum"] / num_tokens,
        "teacher_forcing_group_accuracy": acc["teacher_forcing_group_acc_sum"] / num_tokens,
        "autoregressive_group_match_rate": acc["autoregressive_group_match_sum"] / num_tokens,
        "per_token_group_nll": (acc["per_token_group_nll_sum"] / num_samples).tolist(),
        "per_token_group_accuracy": (acc["per_token_group_acc_sum"] / num_samples).tolist(),
        "per_token_group_match_rate": (acc["per_token_group_match_sum"] / num_samples).tolist(),
    }


def _save_barcode_arrays(
    save_dir: str,
    starts: np.ndarray,
    windows: np.ndarray,
    packed_indices: np.ndarray,
    level_indices: np.ndarray,
    decoded_actions: np.ndarray,
) -> None:
    np.savez_compressed(
        os.path.join(save_dir, "barcode_arrays.npz"),
        starts=starts,
        action_windows=windows,
        packed_indices=packed_indices,
        level_indices=level_indices,
        decoded_actions=decoded_actions,
    )


def _save_plots(results: Dict[str, Any], save_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib is not installed; skipping plots.")
        return

    barcode = results.get("barcode")
    if barcode is not None:
        packed_indices = np.asarray(barcode["packed_indices"], dtype=np.int32)
        level_indices = np.asarray(barcode["level_indices"], dtype=np.int32)
        adjacent = barcode["metrics"].get("adjacent")

        plt.figure(figsize=(12, 6))
        plt.imshow(packed_indices.T, aspect="auto", interpolation="nearest")
        plt.colorbar(label="Packed Token Index")
        plt.xlabel("Sliding-Window Start")
        plt.ylabel("Skill Token Position")
        plt.title("Packed Skill Token Barcode")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "barcode_packed.png"), dpi=200)
        plt.close()

        flattened_levels = level_indices.transpose(1, 2, 0).reshape(-1, level_indices.shape[0])
        plt.figure(figsize=(12, 8))
        plt.imshow(flattened_levels, aspect="auto", interpolation="nearest")
        plt.colorbar(label="FSQ Level Index")
        plt.xlabel("Sliding-Window Start")
        plt.ylabel("Skill Token Position x Level Dimension")
        plt.title("FSQ Level Barcode")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "barcode_levels.png"), dpi=200)
        plt.close()

        if adjacent is not None:
            binned_packed = adjacent["binned_action_vs_packed_flip"]
            binned_level = adjacent["binned_action_vs_level_flip"]
            binned_decoded = adjacent["binned_action_vs_decoded_mae"]

            plt.figure(figsize=(10, 6))
            plt.plot(
                binned_packed["x_mean"],
                binned_packed["y_mean"],
                marker="o",
                label="Packed token flip rate",
            )
            plt.plot(
                binned_level["x_mean"],
                binned_level["y_mean"],
                marker="o",
                label="FSQ level flip rate",
            )
            plt.xlabel("Adjacent Window Action MAE")
            plt.ylabel("Token Change Rate")
            plt.title("Action Distance vs Token Change")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "action_vs_token_change.png"), dpi=200)
            plt.close()

            plt.figure(figsize=(10, 6))
            plt.plot(
                binned_decoded["x_mean"],
                binned_decoded["y_mean"],
                marker="o",
                color="tab:green",
            )
            plt.xlabel("Adjacent Window Action MAE")
            plt.ylabel("Decoded Action MAE")
            plt.title("Action Distance vs Decoded-Action Change")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "action_vs_decoded_change.png"), dpi=200)
            plt.close()

    prior = results.get("prior")
    if prior is not None:
        token_positions = np.arange(len(prior["metrics"]["per_token_teacher_forcing_nll"]))

        plt.figure(figsize=(10, 6))
        plt.plot(
            token_positions,
            prior["metrics"]["per_token_teacher_forcing_nll"],
            marker="o",
            label="Teacher-forcing NLL",
        )
        plt.xlabel("Skill Token Position")
        plt.ylabel("NLL")
        plt.title("Teacher-Forcing Token NLL by Position")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "prior_teacher_forcing_nll.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(10, 6))
        plt.plot(
            token_positions,
            prior["metrics"]["per_token_teacher_forcing_accuracy"],
            marker="o",
            label="Teacher-forcing acc",
        )
        plt.plot(
            token_positions,
            prior["metrics"]["per_token_autoregressive_match_rate"],
            marker="o",
            label="Autoregressive match",
        )
        plt.xlabel("Skill Token Position")
        plt.ylabel("Rate")
        plt.title("Prior Token Prediction Quality by Position")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "prior_token_quality.png"), dpi=200)
        plt.close()

        teacher_hist = prior["metrics"].get("teacher_forcing_level_hamming_hist")
        autoreg_hist = prior["metrics"].get("autoregressive_level_hamming_hist")
        if teacher_hist is not None and autoreg_hist is not None:
            hamming_bins = np.arange(len(teacher_hist))
            plt.figure(figsize=(10, 6))
            plt.bar(
                hamming_bins - 0.18,
                teacher_hist,
                width=0.36,
                label="Teacher forcing",
            )
            plt.bar(
                hamming_bins + 0.18,
                autoreg_hist,
                width=0.36,
                label="Autoregressive",
            )
            plt.xlabel("Number of Mismatched FSQ Levels")
            plt.ylabel("Sample Proportion")
            plt.title("Prediction vs Ground-Truth Level Hamming Distance")
            plt.xticks(hamming_bins)
            plt.grid(alpha=0.3, axis="y")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "prior_level_hamming_hist.png"), dpi=200)
            plt.close()

        ablations = prior.get("ablations", {})
        if ablations:
            plt.figure(figsize=(10, 6))
            for scheme_name, scheme_data in ablations.items():
                metrics = scheme_data["metrics"]
                plt.plot(
                    token_positions,
                    metrics["per_token_group_match_rate"],
                    marker="o",
                    label=scheme_name,
                )
            plt.xlabel("Skill Token Position")
            plt.ylabel("Coarsened Group Match Rate")
            plt.title("Coarsened Token Match by Position")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "prior_coarsened_group_match.png"), dpi=200)
            plt.close()

        hybrid = prior.get("hybrid_prefix")
        if hybrid is not None:
            prefix_lengths = hybrid["prefix_lengths"]
            plt.figure(figsize=(10, 6))
            plt.plot(prefix_lengths, hybrid["hybrid_action_mae"], marker="o")
            plt.xlabel("Oracle Prefix Length")
            plt.ylabel("Decoded Action MAE")
            plt.title("Hybrid Oracle/Predicted Token Decoding")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, "hybrid_prefix_action_mae.png"), dpi=200)
            plt.close()


def _write_summary(results: Dict[str, Any], save_dir: str) -> None:
    lines = []
    lines.append(f"checkpoint_path: {results['checkpoint_path']}")

    barcode = results.get("barcode")
    if barcode is not None:
        lines.append("")
        lines.append("[barcode]")
        lines.append(
            f"demo={barcode['demo_id']} task_index={barcode['task_index']} demo_length={barcode['demo_length']} "
            f"num_windows={barcode['metrics']['num_windows']}"
        )
        lines.append(
            f"oracle_recon_mae={barcode['metrics']['oracle_recon_mae']:.6f} "
            f"oracle_recon_mse={barcode['metrics']['oracle_recon_mse']:.6f}"
        )
        adjacent = barcode["metrics"].get("adjacent")
        if adjacent is not None:
            lines.append(
                f"adjacent_action_mae={adjacent['mean_action_mae']:.6f} "
                f"adjacent_decoded_action_mae={adjacent['mean_decoded_action_mae']:.6f}"
            )
            lines.append(
                f"packed_flip_rate={adjacent['mean_packed_flip_rate']:.6f} "
                f"level_flip_rate={adjacent['mean_level_flip_rate']:.6f}"
            )
            lines.append(
                f"corr(action_mae, packed_flip)={adjacent['action_mae_to_packed_flip_corr']} "
                f"corr(action_mae, level_flip)={adjacent['action_mae_to_level_flip_corr']}"
            )
            smooth_10 = adjacent["smooth_subsets"].get("lowest_10pct_action_mae")
            if smooth_10 is not None:
                lines.append(
                    "lowest_10pct_action_mae: "
                    f"threshold={smooth_10['threshold']:.6f} "
                    f"packed_flip_rate={smooth_10['mean_packed_flip_rate']:.6f} "
                    f"level_flip_rate={smooth_10['mean_level_flip_rate']:.6f} "
                    f"decoded_action_mae={smooth_10['mean_decoded_action_mae']:.6f}"
                )
        if barcode.get("ablations"):
            lines.append("coarsen_ablation:")
            for scheme_name, scheme_data in barcode["ablations"].items():
                scheme_metrics = scheme_data["metrics"]
                scheme_adjacent = scheme_metrics.get("adjacent")
                if scheme_adjacent is None:
                    continue
                lines.append(
                    f"  {scheme_name} target_levels={scheme_data['target_levels']} "
                    f"codebook={scheme_data['effective_codebook_size']} "
                    f"oracle_recon_mae={scheme_metrics['oracle_recon_mae']:.6f} "
                    f"packed_flip_rate={scheme_adjacent['mean_packed_flip_rate']:.6f} "
                    f"level_flip_rate={scheme_adjacent['mean_level_flip_rate']:.6f}"
                )

    prior = results.get("prior")
    if prior is not None:
        metrics = prior["metrics"]
        lines.append("")
        lines.append("[prior]")
        lines.append(
            f"oracle_action_mae={metrics['oracle_action_mae']:.6f} "
            f"prior_action_mae={metrics['prior_action_mae']:.6f} "
            f"prior_minus_oracle_mae_gap={metrics['prior_minus_oracle_mae_gap']:.6f}"
        )
        lines.append(
            f"teacher_forcing_token_nll={metrics['teacher_forcing_token_nll']:.6f} "
            f"teacher_forcing_token_accuracy={metrics['teacher_forcing_token_accuracy']:.6f}"
        )
        lines.append(
            f"autoregressive_token_match_rate={metrics['autoregressive_token_match_rate']:.6f} "
            f"autoregressive_level_match_rate={metrics['autoregressive_level_match_rate']:.6f}"
        )
        if prior.get("hybrid_prefix") is not None:
            lines.append("hybrid_prefix_action_mae:")
            for prefix_length, value in zip(
                prior["hybrid_prefix"]["prefix_lengths"],
                prior["hybrid_prefix"]["hybrid_action_mae"],
            ):
                lines.append(f"  oracle_prefix_{prefix_length}: {value:.6f}")
        if prior.get("ablations"):
            lines.append("coarsen_ablation:")
            for scheme_name, scheme_data in prior["ablations"].items():
                scheme_metrics = scheme_data["metrics"]
                lines.append(
                    f"  {scheme_name} target_levels={scheme_data['target_levels']} "
                    f"codebook={scheme_data['effective_codebook_size']} "
                    f"oracle_action_mae={scheme_metrics['oracle_action_mae']:.6f} "
                    f"prior_action_mae={scheme_metrics['prior_action_mae']:.6f} "
                    f"group_match_rate={scheme_metrics['autoregressive_group_match_rate']:.6f}"
                )

    with open(os.path.join(save_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _analyze_barcode(model, dataset_infos: List[Dict[str, Any]], cfg, save_dir: str) -> Dict[str, Any]:
    selection = _select_demo(dataset_infos, cfg)
    actions = _get_demo_actions(selection["sequence_dataset"], selection["demo_id"])
    windows, starts = _build_padded_windows(
        actions=actions,
        seq_len=cfg.algo.skill_block_size,
        stride=cfg.analysis.barcode.window_stride,
        max_windows=cfg.analysis.barcode.max_windows,
    )
    packed_indices, decoded_actions = _run_autoencoder_over_windows(
        model=model,
        windows=windows,
        batch_size=cfg.analysis.barcode.batch_size,
    )

    packed_tensor = torch.from_numpy(packed_indices).to(model.device)
    level_indices = _indices_to_level_indices(model.autoencoder, packed_tensor).cpu().numpy()
    metrics = _compute_barcode_metrics(
        packed_indices=packed_indices,
        level_indices=level_indices,
        windows=windows,
        decoded_actions=decoded_actions,
    )
    schemes = _get_scheme_targets(model.autoencoder, cfg)
    ablations = _compute_barcode_coarsen_metrics(
        model=model,
        windows=windows,
        level_indices=level_indices,
        schemes=schemes,
        batch_size=cfg.analysis.barcode.batch_size,
    )

    _save_barcode_arrays(
        save_dir=save_dir,
        starts=starts,
        windows=windows,
        packed_indices=packed_indices,
        level_indices=level_indices,
        decoded_actions=decoded_actions,
    )

    return {
        "task_index": int(selection["task_index"]),
        "task_id": None if selection["task_id"] is None else int(selection["task_id"]),
        "demo_index": int(selection["demo_index"]),
        "demo_id": selection["demo_id"],
        "demo_length": int(selection["demo_length"]),
        "starts": starts.tolist(),
        "packed_indices": packed_indices.tolist(),
        "level_indices": level_indices.tolist(),
        "metrics": metrics,
        "ablations": ablations,
    }


def _analyze_prior(model, dataloader, cfg, device: str) -> Optional[Dict[str, Any]]:
    if not hasattr(model, "policy_prior"):
        print("[warn] Model does not have `policy_prior`; skipping prior analysis.")
        return None

    acc = None
    max_batches = cfg.analysis.prior.max_batches
    schemes = _get_scheme_targets(model.autoencoder, cfg)
    group_matrices = {}
    coarse_accumulators = {}
    hybrid_prefix_lengths = sorted(set(int(x) for x in cfg.analysis.ablations.hybrid_prefix_lengths))
    hybrid_abs_sums = {prefix: 0.0 for prefix in hybrid_prefix_lengths}
    hybrid_num_action_values = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, disable=not cfg.analysis.use_tqdm)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        prepared_batch = _prepare_batch(model, batch, device)
        oracle_actions, pred_actions, logits, gt_indices, pred_indices, context = _predict_actions_and_logits(
            model, prepared_batch, cfg.analysis.prior.sampling
        )
        gt_actions = prepared_batch["actions"]
        gt_level_indices = _indices_to_level_indices(model.autoencoder, gt_indices)
        pred_level_indices = _indices_to_level_indices(model.autoencoder, pred_indices)

        if acc is None:
            acc = _init_prior_accumulator(
                action_dim=int(gt_actions.shape[-1]),
                action_len=int(gt_actions.shape[1]),
                token_len=int(gt_indices.shape[1]),
                level_dims=int(gt_level_indices.shape[-1]),
            )

        batch_size = int(gt_actions.shape[0])
        acc["num_samples"] += batch_size
        acc["num_action_values"] += gt_actions.numel()
        acc["num_tokens"] += gt_indices.numel()
        acc["num_levels"] += gt_level_indices.numel()

        oracle_error = oracle_actions - gt_actions
        pred_error = pred_actions - gt_actions
        acc["oracle_abs_sum"] += oracle_error.abs().sum().item()
        acc["oracle_sq_sum"] += oracle_error.square().sum().item()
        acc["prior_abs_sum"] += pred_error.abs().sum().item()
        acc["prior_sq_sum"] += pred_error.square().sum().item()
        acc["prior_vs_oracle_abs_sum"] += (pred_actions - oracle_actions).abs().sum().item()

        teacher_forcing_nll = _teacher_forcing_nll(model, logits, gt_indices)
        teacher_forcing_pred_indices = _teacher_forcing_pred_indices(model, logits)
        teacher_forcing_correct = (teacher_forcing_pred_indices == gt_indices)
        teacher_forcing_pred_levels = _indices_to_level_indices(model.autoencoder, teacher_forcing_pred_indices)
        autoregressive_token_match = (pred_indices == gt_indices)
        autoregressive_level_match = (pred_level_indices == gt_level_indices).float()
        teacher_forcing_level_hamming = (teacher_forcing_pred_levels != gt_level_indices).sum(dim=-1)
        autoregressive_level_hamming = (pred_level_indices != gt_level_indices).sum(dim=-1)

        acc["teacher_forcing_nll_sum"] += teacher_forcing_nll.sum().item()
        acc["teacher_forcing_token_correct_sum"] += teacher_forcing_correct.sum().item()
        acc["autoregressive_token_match_sum"] += autoregressive_token_match.sum().item()
        acc["autoregressive_level_match_sum"] += autoregressive_level_match.sum().item()
        acc["teacher_forcing_level_hamming_hist"] += np.bincount(
            teacher_forcing_level_hamming.reshape(-1).cpu().numpy(),
            minlength=acc["level_dims"] + 1,
        )
        acc["autoregressive_level_hamming_hist"] += np.bincount(
            autoregressive_level_hamming.reshape(-1).cpu().numpy(),
            minlength=acc["level_dims"] + 1,
        )

        acc["per_token_teacher_forcing_nll_sum"] += teacher_forcing_nll.sum(dim=0).cpu().numpy()
        acc["per_token_teacher_forcing_acc_sum"] += teacher_forcing_correct.float().sum(dim=0).cpu().numpy()
        acc["per_token_autoregressive_match_sum"] += autoregressive_token_match.float().sum(dim=0).cpu().numpy()
        acc["per_token_autoregressive_level_match_sum"] += (
            autoregressive_level_match.mean(dim=-1).sum(dim=0).cpu().numpy()
        )

        for prefix in hybrid_prefix_lengths:
            clipped_prefix = max(0, min(prefix, gt_indices.shape[1]))
            hybrid_indices = pred_indices.clone()
            if clipped_prefix > 0:
                hybrid_indices[:, :clipped_prefix] = gt_indices[:, :clipped_prefix]
            hybrid_actions = _decode_model_actions(model, hybrid_indices, context=context)
            hybrid_abs_sums[prefix] += (hybrid_actions - gt_actions).abs().sum().item()
        hybrid_num_action_values += gt_actions.numel()

        if cfg.analysis.ablations.enabled:
            original_levels = _get_fsq_levels(model.autoencoder)
            fine_probs = _packed_probs_from_logits(model, logits)
            for scheme_name, target_levels in schemes.items():
                if scheme_name == "identity":
                    continue
                if scheme_name not in coarse_accumulators:
                    coarse_accumulators[scheme_name] = _init_coarse_prior_accumulator(
                        action_len=int(gt_actions.shape[1]),
                        token_len=int(gt_indices.shape[1]),
                    )
                if scheme_name not in group_matrices:
                    group_matrices[scheme_name] = _build_group_prob_matrix(
                        model.autoencoder,
                        target_levels=target_levels,
                        device=device,
                        max_vocab_size=model.codebook_size,
                    )
                scheme_acc = coarse_accumulators[scheme_name]
                group_matrix = group_matrices[scheme_name]

                gt_coarse = _coarsen_level_indices(gt_level_indices, original_levels, target_levels)
                pred_coarse = _coarsen_level_indices(pred_level_indices, original_levels, target_levels)
                coarse_oracle_actions = _decode_model_actions(
                    model, gt_coarse["representative_packed"], context=context
                )
                coarse_pred_actions = _decode_model_actions(
                    model, pred_coarse["representative_packed"], context=context
                )

                group_probs = torch.matmul(fine_probs, group_matrix)
                group_probs = torch.clamp(group_probs, min=1e-12)
                group_nll = -torch.log(
                    group_probs.gather(-1, gt_coarse["group_indices"].unsqueeze(-1)).squeeze(-1)
                )
                group_acc = torch.argmax(group_probs, dim=-1) == gt_coarse["group_indices"]
                group_match = pred_coarse["group_indices"] == gt_coarse["group_indices"]

                scheme_acc["num_samples"] += batch_size
                scheme_acc["num_action_values"] += gt_actions.numel()
                scheme_acc["num_tokens"] += gt_indices.numel()
                scheme_acc["oracle_abs_sum"] += (coarse_oracle_actions - gt_actions).abs().sum().item()
                scheme_acc["prior_abs_sum"] += (coarse_pred_actions - gt_actions).abs().sum().item()
                scheme_acc["prior_vs_oracle_abs_sum"] += (
                    coarse_pred_actions - coarse_oracle_actions
                ).abs().sum().item()
                scheme_acc["teacher_forcing_group_nll_sum"] += group_nll.sum().item()
                scheme_acc["teacher_forcing_group_acc_sum"] += group_acc.sum().item()
                scheme_acc["autoregressive_group_match_sum"] += group_match.sum().item()
                scheme_acc["per_token_group_nll_sum"] += group_nll.sum(dim=0).cpu().numpy()
                scheme_acc["per_token_group_acc_sum"] += group_acc.float().sum(dim=0).cpu().numpy()
                scheme_acc["per_token_group_match_sum"] += group_match.float().sum(dim=0).cpu().numpy()

    if acc is None:
        return None

    result = {
        "sampling": cfg.analysis.prior.sampling,
        "max_batches": max_batches,
        "metrics": _finalize_prior_metrics(acc),
        "hybrid_prefix": {
            "prefix_lengths": hybrid_prefix_lengths,
            "hybrid_action_mae": [
                hybrid_abs_sums[prefix] / max(hybrid_num_action_values, 1)
                for prefix in hybrid_prefix_lengths
            ],
        },
        "ablations": {
            scheme_name: {
                "target_levels": schemes[scheme_name],
                "effective_codebook_size": int(np.prod(schemes[scheme_name])),
                "metrics": _finalize_coarse_prior_metrics(scheme_acc),
            }
            for scheme_name, scheme_acc in coarse_accumulators.items()
        },
    }
    return result


@hydra.main(config_path="config", config_name="analyze_token_stability", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    device = cfg.device
    _reset_seed(cfg.seed)

    checkpoint_path = _resolve_checkpoint_path(cfg)
    state_dict = utils.load_state(checkpoint_path)
    checkpoint_stage = state_dict.get("stage", cfg.stage)
    model = None
    used_saved_config = False
    if "config" in state_dict:
        try:
            print("autoloading based on saved parameters")
            model = instantiate(state_dict["config"]["algo"]["policy"], shape_meta=cfg.task.shape_meta)
            used_saved_config = True
        except Exception as exc:
            print(f"[warn] Failed to instantiate saved config: {exc}")
            print("[warn] Falling back to current Hydra config.")
    if model is None:
        model = instantiate(cfg.algo.policy, shape_meta=cfg.task.shape_meta)
    model.to(device)
    _sync_module_device(model, device)
    model.eval()
    try:
        model.load_state_dict(state_dict["model"])
    except RuntimeError as exc:
        short_exc = str(exc).splitlines()[0]
        print(f"[warn] Strict state_dict load failed: {short_exc}")
        if not cfg.analysis.prior.enabled:
            print("[warn] Prior analysis is disabled; loading compatible weights while skipping `policy_prior`.")
            loaded_count, ignored_count = _load_state_dict_filtered(
                model,
                state_dict["model"],
                ignore_prefixes=("policy_prior",),
            )
            print(
                f"[info] Filtered weight load complete: loaded={loaded_count} tensors, "
                f"ignored_prefix_tensors={ignored_count}"
            )
        else:
            print("[warn] Falling back to soft_load_state_dict for compatibility.")
            utils.soft_load_state_dict(model, state_dict["model"])

    dataset = instantiate(cfg.task.dataset)
    model.preprocess_dataset(dataset, use_tqdm=cfg.analysis.use_tqdm)
    dataset_infos = _unwrap_sequence_datasets(dataset)
    dataloader = None
    if cfg.analysis.prior.enabled:
        dataloader = instantiate(cfg.analysis_dataloader, dataset=dataset)

    save_dir = _get_analysis_dir(cfg, stage=checkpoint_stage)
    os.makedirs(save_dir, exist_ok=True)

    print("Saving to:", save_dir)
    print("Analyzing token stability...")

    results: Dict[str, Any] = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_stage": checkpoint_stage,
        "used_saved_config": used_saved_config,
        "barcode": None,
        "prior": None,
    }

    if cfg.analysis.barcode.enabled:
        results["barcode"] = _analyze_barcode(model, dataset_infos, cfg, save_dir)
        adjacent = results["barcode"]["metrics"].get("adjacent")
        if adjacent is None:
            print(
                f"[info] barcode demo={results['barcode']['demo_id']} | "
                f"oracle_recon_mae={results['barcode']['metrics']['oracle_recon_mae']:.5f}"
            )
        else:
            print(
                f"[info] barcode demo={results['barcode']['demo_id']} | "
                f"oracle_recon_mae={results['barcode']['metrics']['oracle_recon_mae']:.5f} | "
                f"packed_flip={adjacent['mean_packed_flip_rate']:.5f} | "
                f"level_flip={adjacent['mean_level_flip_rate']:.5f}"
            )

    if cfg.analysis.prior.enabled:
        results["prior"] = _analyze_prior(model, dataloader, cfg, device)
        if results["prior"] is not None:
            metrics = results["prior"]["metrics"]
            print(
                f"[info] prior oracle_mae={metrics['oracle_action_mae']:.5f} | "
                f"prior_mae={metrics['prior_action_mae']:.5f} | "
                f"teacher_forcing_nll={metrics['teacher_forcing_token_nll']:.5f} | "
                f"autoregressive_match={metrics['autoregressive_token_match_rate']:.5f}"
            )

    with open(os.path.join(save_dir, "data.json"), "w") as f:
        json.dump(results, f, indent=2)

    _write_summary(results, save_dir)
    _save_plots(results, save_dir)


if __name__ == "__main__":
    main()
