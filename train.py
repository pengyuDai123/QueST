import os
import time
import math
import hydra
import wandb
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm
from pathlib import Path
import warnings

import torch
import torch.nn as nn
import quest.utils.utils as utils
from pyinstrument import Profiler
from quest.utils.logger import Logger
import gc

OmegaConf.register_new_resolver("eval", eval, replace=True)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _format_progress_bar(current, total, width=24):
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(math.floor(ratio * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {ratio * 100:5.1f}%"


def _configure_trainable_parameters(model, cfg):
    only_tgca = bool(getattr(cfg.training, "only_train_learnable_tgca", False))
    only_action_refiner = bool(getattr(cfg.training, "only_train_action_refiner", False))
    only_tgca_and_refiner = bool(getattr(cfg.training, "only_train_tgca_and_action_refiner", False))
    freeze_tgca = bool(getattr(cfg.training, "freeze_learnable_tgca", False))
    train_decoder_last_n = int(getattr(cfg.training, "train_decoder_last_n_layers", 0))

    if (
        not only_tgca
        and not only_action_refiner
        and not only_tgca_and_refiner
        and not freeze_tgca
        and train_decoder_last_n <= 0
    ):
        return

    exclusive_modes = int(only_tgca) + int(only_action_refiner) + int(only_tgca_and_refiner)
    if exclusive_modes > 1:
        raise ValueError("Only one of only_train_learnable_tgca / only_train_action_refiner / only_train_tgca_and_action_refiner can be true")
    if (only_tgca or only_action_refiner or only_tgca_and_refiner) and (freeze_tgca or train_decoder_last_n > 0):
        raise ValueError("Exclusive module-only training modes cannot be combined with freeze_learnable_tgca/train_decoder_last_n_layers")

    tgca_fragments = ("learnable_tgca_", ".tgca_adapter.")
    action_refiner_fragments = ("action_refiner.",)
    trainable_params = 0
    frozen_params = 0
    selected_decoder_prefixes = set()
    if train_decoder_last_n > 0 and hasattr(model, "policy_prior") and hasattr(model.policy_prior, "decoder"):
        layers = getattr(model.policy_prior.decoder, "layers", None)
        if layers is not None:
            num_layers = len(layers)
            start_idx = max(0, num_layers - train_decoder_last_n)
            selected_decoder_prefixes = {
                f"policy_prior.decoder.layers.{idx}." for idx in range(start_idx, num_layers)
            }

    for name, param in model.named_parameters():
        is_tgca = any(fragment in name for fragment in tgca_fragments)
        is_action_refiner = any(fragment in name for fragment in action_refiner_fragments)
        is_selected_decoder = any(name.startswith(prefix) for prefix in selected_decoder_prefixes)

        if only_tgca:
            should_train = is_tgca
        elif only_action_refiner:
            should_train = is_action_refiner
        elif only_tgca_and_refiner:
            should_train = is_tgca or is_action_refiner
        elif freeze_tgca or train_decoder_last_n > 0:
            should_train = False
            if train_decoder_last_n > 0 and is_selected_decoder and not is_tgca:
                should_train = True
            elif train_decoder_last_n <= 0 and not is_tgca:
                should_train = True
        else:
            should_train = param.requires_grad
        param.requires_grad = should_train
        if should_train:
            trainable_params += param.numel()
        else:
            frozen_params += param.numel()

    if only_tgca:
        mode = "only_train_learnable_tgca=true"
    elif only_action_refiner:
        mode = "only_train_action_refiner=true"
    elif only_tgca_and_refiner:
        mode = "only_train_tgca_and_action_refiner=true"
    elif train_decoder_last_n > 0:
        mode = f"freeze_learnable_tgca=true | train_decoder_last_n_layers={train_decoder_last_n}"
    else:
        mode = "freeze_learnable_tgca=true"
    print(f"[info] {mode} | trainable_params={trainable_params} | frozen_params={frozen_params}")

@hydra.main(config_path="config", version_base=None)
def main(cfg):
    device = cfg.device
    seed = cfg.seed
    torch.manual_seed(seed)
    train_cfg = cfg.training

    # create model
    model = instantiate(cfg.algo.policy,
                        shape_meta=cfg.task.shape_meta)
    model.to(device)
    model.train()
    _configure_trainable_parameters(model, cfg)

    # start training
    optimizers = model.get_optimizers()
    schedulers = model.get_schedulers(optimizers)

    scaler = torch.cuda.amp.GradScaler(enabled=train_cfg.use_amp)

    experiment_dir, experiment_name = utils.get_experiment_dir(cfg)
    os.makedirs(experiment_dir, exist_ok=True)

    start_epoch, steps, wandb_id = 0, 0, None
    if train_cfg.auto_continue:
        checkpoint_path = experiment_dir.rsplit('/', 1)[0] + f'/stage_{cfg.stage - 1}'
        if 'libero' in checkpoint_path and cfg.stage == 2:
            checkpoint_path = checkpoint_path.replace('10', '90') # since we want to initialize the model from the libero_90 benchmark
    elif train_cfg.resume and len(os.listdir(experiment_dir)) > 0: 
        checkpoint_path = experiment_dir
    else: 
        checkpoint_path = cfg.checkpoint_path
    
    if checkpoint_path is not None:
        checkpoint_path = utils.get_latest_checkpoint(checkpoint_path)
        print(f'loading from checkpoint {checkpoint_path}')
        state_dict = utils.load_state(checkpoint_path)
        loaded_state_dict = state_dict['model']
        
        # Below line allows loading state dicts with some mismatched parameters
        utils.soft_load_state_dict(model, loaded_state_dict)
        # resuming training since we are loading a checkpoint training the same stage
        if cfg.stage == state_dict['stage']:
            if train_cfg.resume_optimizers:
                print('loading from checkpoint')
                for optimizer, opt_state_dict in zip(optimizers, state_dict['optimizers']):
                    optimizer.load_state_dict(opt_state_dict)
                for scheduler, sch_state_dict in zip(schedulers, state_dict['schedulers']):
                    scheduler.load_state_dict(sch_state_dict)
                scaler.load_state_dict(state_dict['scaler'])
                start_epoch = state_dict['epoch']
                steps = state_dict['steps']
                wandb_id = state_dict['wandb_id']
            else:
                print('loaded model weights only (optimizer/scheduler reset)')
    else:
        print('starting from scratch')

    dataset = instantiate(cfg.task.dataset)
    model.preprocess_dataset(dataset, use_tqdm=train_cfg.use_tqdm)
    train_dataloader = instantiate(
        cfg.train_dataloader, 
        dataset=dataset)


    if cfg.rollout.enabled:
        env_runner = instantiate(cfg.task.env_runner)
        # rollout_results = env_runner.run(model, n_video=cfg.rollout.n_video, do_tqdm=train_cfg.use_tqdm) # for debugging env runner before starting training
    
    print('Saving to:', experiment_dir)
    print('Experiment name:', experiment_name)

    wandb.init(
        dir=experiment_dir,
        name=experiment_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        id=wandb_id,
        **cfg.logging
    )

    logger = Logger(train_cfg.log_interval)

    print('Training...')

    for epoch in range(start_epoch, train_cfg.n_epochs + 1):
        t0 = time.time()
        model.train()
        training_loss = 0.0
        total_batches = len(train_dataloader)
        if train_cfg.cut:
            total_batches = min(total_batches, train_cfg.cut + 2)
        if train_cfg.do_profile:
            profiler = Profiler()
            profiler.start()
        for idx, data in enumerate(tqdm(train_dataloader, disable=not train_cfg.use_tqdm)):
            data = utils.map_tensor_to_device(data, device)
            
            for optimizer in optimizers:
                optimizer.zero_grad()

            with torch.autograd.set_detect_anomaly(False):
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=train_cfg.use_amp):
                    loss, info = model.compute_loss(data)
            
                scaler.scale(loss).backward()
            
            for optimizer in optimizers:
                scaler.unscale_(optimizer)
            if train_cfg.grad_clip is not None:
                grad_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg.grad_clip
                )

            for optimizer in optimizers:
                scaler.step(optimizer)
            
            scaler.update()

            info.update({
                'epoch': epoch
            })
            if train_cfg.grad_clip is not None:
                info.update({
                    "grad_norm": grad_norm.item(),
                })  
            info = {cfg.logging_folder: info}
            training_loss += loss.item()
            steps += 1
            logger.update(info, steps)

            batch_idx = idx + 1
            should_log_progress = (
                not train_cfg.use_tqdm
                and train_cfg.progress_log_interval > 0
                and (
                    batch_idx == 1
                    or batch_idx % train_cfg.progress_log_interval == 0
                    or batch_idx == total_batches
                )
            )
            if should_log_progress:
                elapsed = time.time() - t0
                avg_batch_time = elapsed / batch_idx
                remaining_batches = max(total_batches - batch_idx, 0)
                eta_minutes = (remaining_batches * avg_batch_time) / 60
                progress_bar = _format_progress_bar(batch_idx, total_batches)
                print(
                    f"[progress] Epoch {epoch:3d} | {progress_bar} "
                    f"| batch {batch_idx:4d}/{total_batches:4d} "
                    f"| loss {loss.item():.5f} | eta {eta_minutes:5.2f} min"
                )

            if train_cfg.cut and idx > train_cfg.cut:
                break

        if train_cfg.do_profile:
            profiler.stop()
            profiler.print()

        training_loss /= len(train_dataloader)
        t1 = time.time()
        print(
            f"[info] Epoch: {epoch:3d} | train loss: {training_loss:5.5f} | time: {(t1-t0)/60:4.2f}"
        )

        if epoch % train_cfg.save_interval == 0 and epoch > 0:
            if cfg.training.save_all_checkpoints:
                model_checkpoint_name_ep = os.path.join(
                        experiment_dir, f"multitask_model_epoch_{epoch:04d}.pth"
                    )
            else:
                model_checkpoint_name_ep = os.path.join(
                        experiment_dir, f"multitask_model.pth"
                    )
            utils.save_state({
                'model': model,
                'optimizers': optimizers,
                'schedulers': schedulers,
                'scaler': scaler,
                'epoch': epoch,
                'stage': cfg.stage,
                'steps': steps,
                'wandb_id': wandb.run.id,
                'experiment_dir': experiment_dir,
                'experiment_name': experiment_name,
                'config': OmegaConf.to_container(cfg, resolve=True)
            }, model_checkpoint_name_ep)

        if cfg.rollout.enabled and epoch > 0 and epoch % cfg.rollout.interval == 0:
            rollout_results = env_runner.run(model, n_video=cfg.rollout.n_video, do_tqdm=train_cfg.use_tqdm)
            print(
                f"[info]     success rate: {rollout_results['rollout']['overall_success_rate']:1.3f} \
                    | environments solved: {rollout_results['rollout']['environments_solved']}")
            logger.log(rollout_results, step=steps)
        [scheduler.step() for scheduler in schedulers]
    print("[info] finished learning\n")
    wandb.finish()

if __name__ == "__main__":
    main()
