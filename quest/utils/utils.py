import copy
import json
import os
import random
from pathlib import Path
import quest.utils.tensor_utils as TensorUtils
import numpy as np
import torch
import torch.nn as nn
import warnings
from natsort import natsorted
from omegaconf import OmegaConf


def _generation_cfg_to_dict(generation_cfg):
    if generation_cfg is None:
        return {}
    if isinstance(generation_cfg, dict):
        return copy.deepcopy(generation_cfg)
    return OmegaConf.to_container(generation_cfg, resolve=True)


def normalize_generation_config(generation_cfg):
    cfg = _generation_cfg_to_dict(generation_cfg)
    if not cfg:
        return {}

    adaptive_cfg = dict(cfg.get("adaptive_decoding", {}) or {})
    legacy_adaptive_keys = {
        "adaptive_enabled": "enabled",
        "entropy_threshold": "entropy_threshold",
        "soft_top_n": "soft_top_n",
        "soft_top_p": "soft_top_p",
        "dynamic_entropy_enabled": "dynamic_entropy_enabled",
        "dynamic_entropy_low_threshold": "dynamic_entropy_low_threshold",
        "dynamic_entropy_high_threshold": "dynamic_entropy_high_threshold",
        "dynamic_entropy_mid_top_n": "dynamic_entropy_mid_top_n",
        "dynamic_entropy_high_top_n": "dynamic_entropy_high_top_n",
        "candidate_strategy": "candidate_strategy",
        "levelwise_feedback_mode": "levelwise_feedback_mode",
        "hybrid_alpha": "hybrid_alpha",
        "anchor_scale": "anchor_scale",
        "persistence_window": "persistence_window",
        "delayed_commitment": "delayed_commitment",
        "boundary_only": "boundary_only",
        "trigger_only": "trigger_only",
    }
    for legacy_key, adaptive_key in legacy_adaptive_keys.items():
        if legacy_key in cfg:
            adaptive_cfg[adaptive_key] = cfg[legacy_key]
    if adaptive_cfg:
        cfg["adaptive_decoding"] = adaptive_cfg

    tgca_cfg = dict(cfg.get("tgca", {}) or {})
    legacy_tgca_keys = {
        "tgca_enabled": "enabled",
        "tgca_alpha": "alpha",
        "tgca_obs_mix": "obs_mix",
        "tgca_time_decay": "time_decay",
        "tgca_early_window": "early_window",
        "tgca_use_time": "use_time",
        "tgca_use_state_summary": "use_state_summary",
        "tgca_use_visual_summary": "use_visual_summary",
        "tgca_use_task_token": "use_task_token",
        "tgca_use_obs_summary": "use_obs_summary",
        "tgca_state_scale": "state_scale",
        "tgca_task_scale": "task_scale",
        "tgca_visual_scale": "visual_scale",
    }
    for legacy_key, tgca_key in legacy_tgca_keys.items():
        if legacy_key in cfg:
            tgca_cfg[tgca_key] = cfg[legacy_key]
    if tgca_cfg:
        cfg["tgca"] = tgca_cfg

    return cfg


def apply_generation_settings(prior, generation_cfg):
    cfg = normalize_generation_config(generation_cfg)
    if not cfg or prior is None:
        return

    sampling_mode = cfg.get("sampling_mode", None)
    top_p = cfg.get("top_p", None)
    if hasattr(prior, "configure_sampling"):
        prior.configure_sampling(sampling_mode=sampling_mode, top_p=top_p)

    temperature = cfg.get("temperature", None)
    if temperature is not None and hasattr(prior, "temperature"):
        prior.temperature = float(temperature)

    adaptive_cfg = cfg.get("adaptive_decoding", None)
    if adaptive_cfg is not None and hasattr(prior, "configure_adaptive_decoding"):
        adaptive_cfg = dict(adaptive_cfg)
        enabled = bool(adaptive_cfg.pop("enabled", False))
        if enabled:
            prior.configure_adaptive_decoding(enabled=True, **adaptive_cfg)
        elif hasattr(prior, "disable_adaptive_decoding"):
            prior.disable_adaptive_decoding()

    tgca_cfg = cfg.get("tgca", None)
    if tgca_cfg is not None and hasattr(prior, "configure_tgca"):
        tgca_cfg = dict(tgca_cfg)
        enabled = bool(tgca_cfg.pop("enabled", False))
        if enabled:
            prior.configure_tgca(enabled=True, **tgca_cfg)
        elif hasattr(prior, "disable_tgca"):
            prior.disable_tgca()

def get_experiment_dir(cfg, evaluate=False, allow_overlap=False):
    # if eval_flag:
    #     prefix = "evaluations"
    # else:
    #     prefix = "experiments"
    #     if cfg.pretrain_model_path != "":
    #         prefix += "_finetune"

    prefix = cfg.output_prefix
    if evaluate:
        prefix = os.path.join(prefix, 'evaluate')

    experiment_dir = (
        f"{prefix}/{cfg.task.suite_name}/{cfg.task.benchmark_name}/"
        + f"{cfg.algo.name}/{cfg.exp_name}"
    )
    if cfg.variant_name is not None:
        experiment_dir += f'/{cfg.variant_name}'
    
    if cfg.seed != 10000:
        experiment_dir += f'/{cfg.seed}'

    if cfg.make_unique_experiment_dir:
        # look for the most recent run
        experiment_id = 0
        if os.path.exists(experiment_dir):
            for path in Path(experiment_dir).glob("run_*"):
                if not path.is_dir():
                    continue
                try:
                    folder_id = int(str(path).split("run_")[-1])
                    if folder_id > experiment_id:
                        experiment_id = folder_id
                except BaseException:
                    pass
            experiment_id += 1

        experiment_dir += f"/run_{experiment_id:03d}"
    else:
        experiment_dir += f'/stage_{cfg.stage}'
        
        if not allow_overlap and not cfg.training.resume:
            assert not os.path.exists(experiment_dir), \
                f'cfg.make_unique_experiment_dir=false but {experiment_dir} is already occupied'

    experiment_name = "_".join(experiment_dir.split("/")[len(cfg.output_prefix.split('/')):])
    return experiment_dir, experiment_name

def get_latest_checkpoint(checkpoint_dir):
    if os.path.isfile(checkpoint_dir):
        return checkpoint_dir

    onlyfiles = [f for f in os.listdir(checkpoint_dir) if os.path.isfile(os.path.join(checkpoint_dir, f))]
    onlyfiles = natsorted(onlyfiles)
    best_file = onlyfiles[-1]
    return os.path.join(checkpoint_dir, best_file)

def soft_load_state_dict(model, loaded_state_dict):
    # loaded_state_dict['task_encoder.weight'] = loaded_state_dict['task_encodings.weight']
    
    current_model_dict = model.state_dict()
    new_state_dict = {}

    for k in current_model_dict.keys():
        if k in loaded_state_dict:
            v = loaded_state_dict[k]
            if not hasattr(v, 'size') or v.size() == current_model_dict[k].size():
                new_state_dict[k] = v
            else:
                warnings.warn(f'Cannot load checkpoint parameter {k} with shape {loaded_state_dict[k].shape}'
                            f'into model with corresponding parameter shape {current_model_dict[k].shape}. Skipping')
                new_state_dict[k] = current_model_dict[k]
        else:
            new_state_dict[k] = current_model_dict[k]
            warnings.warn(f'Model parameter {k} does not exist in checkpoint. Skipping')
    for k in loaded_state_dict.keys():
        if k not in current_model_dict:
            warnings.warn(f'Loaded checkpoint parameter {k} does not exist in model. Skipping')
    
    model.load_state_dict(new_state_dict)

def map_tensor_to_device(data, device):
    """Move data to the device specified by device."""
    return TensorUtils.map_tensor(
        data, lambda x: safe_device(x, device=device)
    )

def safe_device(x, device="cpu"):
    if device == "cpu":
        return x.cpu()
    elif "cuda" in device:
        if torch.cuda.is_available():
            return x.to(device)
        else:
            return x.cpu()

def extract_state_dicts(inp):

    if not (isinstance(inp, dict) or isinstance(inp, list)):
        if hasattr(inp, 'state_dict'):
            return inp.state_dict()
        else:
            return inp
    elif isinstance(inp, list):
        out_list = []
        for value in inp:
            out_list.append(extract_state_dicts(value))
        return out_list
    else:
        out_dict = {}
        for key, value in inp.items():
            out_dict[key] = extract_state_dicts(value)
        return out_dict
        
def save_state(state_dict, path):
    save_dict = extract_state_dicts(state_dict)
    torch.save(save_dict, path)

def load_state(path):
    return torch.load(path, map_location="cpu")


def merge_policy_config_with_checkpoint(cfg, state_dict):
    if "config" not in state_dict:
        return copy.deepcopy(cfg.algo.policy)

    saved_policy_cfg = OmegaConf.create(state_dict["config"]["algo"]["policy"])
    current_policy_cfg = OmegaConf.create(OmegaConf.to_container(cfg.algo.policy, resolve=True))
    return OmegaConf.merge(current_policy_cfg, saved_policy_cfg)

def torch_save_model(model, optimizer, scheduler, model_path, cfg=None):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "cfg": cfg,
        },
        model_path,
    )

def torch_load_model(model_path):
    checkpoint = torch.load(model_path, map_location="cpu")
    return checkpoint["model_state_dict"], checkpoint["optimizer_state_dict"], checkpoint["scheduler_state_dict"], checkpoint["cfg"]
