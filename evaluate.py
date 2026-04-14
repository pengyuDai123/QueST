import os
import time
import random
import hydra
import wandb
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
import quest.utils.utils as utils
from pyinstrument import Profiler
import json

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


def _configure_generation(model, cfg):
    generation_cfg = getattr(cfg, "generation", None)
    if generation_cfg is None:
        return

    prior = getattr(model, "policy_prior", None)
    if prior is None:
        return
    utils.apply_generation_settings(prior, generation_cfg)


def _select_rollouts_for_metrics(env_runner, env_rollouts):
    candidate_rollouts = list(env_rollouts)[: int(env_runner.rollouts_per_env)]
    target_count = min(
        int(getattr(env_runner, "metric_rollouts_per_env", env_runner.rollouts_per_env)),
        len(candidate_rollouts),
    )
    rollout_selection = getattr(env_runner, "rollout_selection", "first")
    if rollout_selection == "first":
        return candidate_rollouts[:target_count]
    if rollout_selection == "topk":
        ranked_rollouts = sorted(
            candidate_rollouts,
            key=lambda item: (int(bool(item[0])), float(item[1])),
            reverse=True,
        )
        return ranked_rollouts[:target_count]
    raise ValueError(f"Unsupported rollout_selection: {rollout_selection}")


def _run_with_top_of_m(env_runner, policy, n_video=0, do_tqdm=False, save_video_fn=None):
    env_names = env_runner.env_names
    successes, per_env_any_success, rewards = [], [], []
    per_env_success_rates, per_env_rewards = {}, {}
    videos = {}

    for env_name in tqdm(env_names, disable=not do_tqdm):
        any_success = False
        env_succs, env_rews, env_video = [], [], []
        candidate_rollouts = env_runner.run_policy_in_env(env_name, policy, render=n_video > 0)
        selected_rollouts = _select_rollouts_for_metrics(env_runner, candidate_rollouts)

        for i, (success, total_reward, episode) in enumerate(selected_rollouts):
            any_success = any_success or success
            successes.append(success)
            env_succs.append(success)
            env_rews.append(total_reward)
            rewards.append(total_reward)

            if i < n_video:
                if save_video_fn is not None:
                    video_hwc = np.array(episode["render"])
                    video_chw = video_hwc.transpose((0, 3, 1, 2))
                    save_video_fn(video_chw, env_name, i)
                else:
                    env_video.extend(episode["render"])

        per_env_success_rates[env_name] = np.mean(env_succs) if env_succs else 0.0
        per_env_rewards[env_name] = np.mean(env_rews) if env_rews else 0.0
        per_env_any_success.append(any_success)

        if len(env_video) > 0:
            video_hwc = np.array(env_video)
            video_chw = video_hwc.transpose((0, 3, 1, 2))
            videos[env_name] = wandb.Video(video_chw, fps=env_runner.fps)

    output = {}
    output["rollout"] = {
        "overall_success_rate": np.mean(successes) if successes else 0.0,
        "overall_average_reward": np.mean(rewards) if rewards else 0.0,
        "environments_solved": int(np.sum(per_env_any_success)),
        "candidate_rollouts_per_env": int(env_runner.rollouts_per_env),
        "selected_rollouts_per_env": int(
            min(
                getattr(env_runner, "metric_rollouts_per_env", env_runner.rollouts_per_env),
                env_runner.rollouts_per_env,
            )
        ),
        "rollout_selection": getattr(env_runner, "rollout_selection", "first"),
    }
    output["rollout_success_rate"] = {
        env_name: per_env_success_rates[env_name] for env_name in env_names
    }
    output["rollout_average_reward"] = {
        env_name: per_env_rewards[env_name] for env_name in env_names
    }
    if len(videos) > 0:
        output["rollout_videos"] = {env_name: videos[env_name] for env_name in videos}
    return output


def _write_summary(save_dir, output_data, checkpoint_path):
    if "runs" in output_data:
        return

    rollout = output_data["rollout"]
    lines = [
        f"checkpoint_path: {checkpoint_path}",
        f"overall_success_rate={rollout['overall_success_rate']:.6f}",
        f"overall_average_reward={rollout['overall_average_reward']:.6f}",
        f"environments_solved={rollout['environments_solved']}",
    ]
    if "candidate_rollouts_per_env" in rollout:
        lines.append(f"candidate_rollouts_per_env={rollout['candidate_rollouts_per_env']}")
    if "selected_rollouts_per_env" in rollout:
        lines.append(f"selected_rollouts_per_env={rollout['selected_rollouts_per_env']}")
    if "rollout_selection" in rollout:
        lines.append(f"rollout_selection={rollout['rollout_selection']}")
    lines.append("")
    lines.append("[per_env_success_rate]")
    for env_name, value in output_data.get("rollout_success_rate", {}).items():
        lines.append(f"{env_name}={value:.6f}")
    with open(os.path.join(save_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


@hydra.main(config_path="config", config_name='evaluate', version_base=None)
def main(cfg):
    device = cfg.device
    seed = cfg.seed
    torch.manual_seed(seed)
    train_cfg = cfg.training
    OmegaConf.resolve(cfg)
    
    # create model
    save_dir, _ = utils.get_experiment_dir(cfg, evaluate=True, allow_overlap=True)
    os.makedirs(save_dir, exist_ok=True)

    if cfg.checkpoint_path is None:
        # Basically if you don't provide a checkpoint path it will automatically find one corresponding
        # to the experiment/variant name you provide
        checkpoint_path, _ = utils.get_experiment_dir(cfg, evaluate=False, allow_overlap=True)
        checkpoint_path = utils.get_latest_checkpoint(checkpoint_path)
    else:
        checkpoint_path = utils.get_latest_checkpoint(cfg.checkpoint_path)
    state_dict = utils.load_state(checkpoint_path)
    
    if 'config' in state_dict:
        print('autoloading based on saved parameters')
        policy_cfg = utils.merge_policy_config_with_checkpoint(cfg, state_dict)
        model = instantiate(policy_cfg, shape_meta=cfg.task.shape_meta)
    else:
        model = instantiate(cfg.algo.policy,
                            shape_meta=cfg.task.shape_meta)
    model.to(device)
    _sync_module_device(model, device)
    model.eval()

    model.load_state_dict(state_dict['model'])
    _configure_generation(model, cfg)

    env_runner = instantiate(cfg.task.env_runner)
    
    print('Saving to:', save_dir)
    print('Running evaluation...')

    def save_video_fn(video_chw, env_name, idx):
        from moviepy.editor import ImageSequenceClip
        video_dir = os.path.join(save_dir, 'videos', env_name)
        os.makedirs(video_dir, exist_ok=True)
        save_path = os.path.join(video_dir, f'{idx}.mp4')
        clip = ImageSequenceClip(list(video_chw.transpose(0, 2, 3, 1)), fps=24)
        clip.write_videofile(save_path, fps=24, verbose=False, logger=None)

    def save_video_fn_for_run(run_name):
        def _save(video_chw, env_name, idx):
            from moviepy.editor import ImageSequenceClip
            video_dir = os.path.join(save_dir, 'videos', run_name, env_name)
            os.makedirs(video_dir, exist_ok=True)
            save_path = os.path.join(video_dir, f'{idx}.mp4')
            clip = ImageSequenceClip(list(video_chw.transpose(0, 2, 3, 1)), fps=24)
            clip.write_videofile(save_path, fps=24, verbose=False, logger=None)
        return _save

    if train_cfg.do_profile:
        profiler = Profiler()
        profiler.start()

    run_results = {}
    for run_name, run_cfg in _build_ablation_runs(cfg):
        model.clear_modality_ablation()
        model.set_modality_ablation(**run_cfg)
        _reset_eval_seed(seed)
        run_save_video_fn = save_video_fn if run_name == "full" else save_video_fn_for_run(run_name)
        if hasattr(env_runner, "run_policy_in_env"):
            rollout_results = _run_with_top_of_m(
                env_runner,
                model,
                n_video=cfg.rollout.n_video,
                do_tqdm=train_cfg.use_tqdm,
                save_video_fn=run_save_video_fn,
            )
        else:
            rollout_results = env_runner.run(
                model,
                n_video=cfg.rollout.n_video,
                do_tqdm=train_cfg.use_tqdm,
                save_video_fn=run_save_video_fn,
            )
        rollout_results["modality_ablation"] = run_cfg
        run_results[run_name] = rollout_results
        print(
            f"[info] run={run_name:>16s} | success rate: {rollout_results['rollout']['overall_success_rate']:1.3f} "
            f"| environments solved: {rollout_results['rollout']['environments_solved']}"
        )

    if train_cfg.do_profile:
        profiler.stop()
        profiler.print()

    if len(run_results) == 1 and "full" in run_results:
        output_data = run_results["full"]
    else:
        output_data = {"runs": run_results}

    with open(os.path.join(save_dir, 'data.json'), 'w') as f:
        json.dump(output_data, f)
    _write_summary(save_dir, output_data, checkpoint_path)


if __name__ == "__main__":
    main()
