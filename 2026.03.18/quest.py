import torch
import torch.nn.functional as F
import numpy as np
import quest.utils.tensor_utils as TensorUtils
import itertools
from torch import nn

from quest.algos.base import ChunkPolicy


class QueST(ChunkPolicy):
    def __init__(self,
                 autoencoder,
                 policy_prior,
                 stage,
                 loss_fn,
                 l1_loss_scale,
                 action_refiner=None,
                 action_refiner_loss_scale: float = 0.0,
                 traj_encoder=None,
                 traj_predictor=None,
                 traj_noise_std: float = 0.0,
                 traj_loss_scale: float = 0.0,
                 traj_pred_in_train_prob: float = 0.0,
                 task_contrastive_weight: float = 0.0,
                 task_contrastive_margin: float = 0.0,
                 **kwargs
                 ):
        super().__init__(**kwargs)
        self.autoencoder = autoencoder
        self.policy_prior = policy_prior
        self.stage = stage

        self.start_token = self.policy_prior.start_token
        self.l1_loss_scale = l1_loss_scale if stage == 2 else 0
        self.action_refiner = action_refiner if stage > 0 else None
        self.action_refiner_loss_scale = float(action_refiner_loss_scale) if stage > 0 else 0.0
        if hasattr(autoencoder, 'codebook_size') and autoencoder.codebook_size is not None:
            self.codebook_size = int(autoencoder.codebook_size)
        elif hasattr(autoencoder, 'vq') and hasattr(autoencoder.vq, 'codebook_size'):
            self.codebook_size = int(autoencoder.vq.codebook_size)
        elif getattr(autoencoder, 'fsq_level', None) is not None:
            self.codebook_size = int(np.array(autoencoder.fsq_level).prod())
        else:
            raise AttributeError('Unable to determine autoencoder codebook size.')
        self.quantizer_levels = None
        if hasattr(autoencoder, 'quantizer_levels') and autoencoder.quantizer_levels is not None:
            self.quantizer_levels = [int(v) for v in autoencoder.quantizer_levels]
        elif getattr(autoencoder, 'fsq_level', None) is not None:
            self.quantizer_levels = [int(v) for v in autoencoder.fsq_level]
        if getattr(self.policy_prior, "prediction_mode", "packed") == "level":
            if self.quantizer_levels is None:
                raise ValueError("Level-wise prior requires quantizer levels from the autoencoder.")
            if hasattr(self.policy_prior, "configure_levels"):
                self.policy_prior.configure_levels(self.quantizer_levels)
        
        self.loss = loss_fn

        self.traj_encoder = traj_encoder
        self.traj_predictor = traj_predictor
        self.traj_noise_std = float(traj_noise_std)
        self.traj_loss_scale = float(traj_loss_scale)
        self.traj_pred_in_train_prob = float(traj_pred_in_train_prob)
        self.task_contrastive_weight = float(task_contrastive_weight)
        self.task_contrastive_margin = float(task_contrastive_margin)
        self._traj_loss_fn = nn.MSELoss()

    def _split_obs_embeddings(self, obs_emb):
        if obs_emb.dim() == 4:
            if self.obs_reduction in ("cat_tokens", "cat_tokens_lowdim_summary"):
                obs_summary = obs_emb[:, :, 0, :]
            else:
                obs_summary = obs_emb.mean(dim=2)
            b, t, m, e = obs_emb.shape
            obs_tokens = obs_emb.reshape(b, t * m, e)
            return obs_summary, obs_tokens
        return obs_emb, obs_emb

    def _sample_task_swap(self, data, task_emb):
        if ("task_id" not in data) or (task_emb.shape[0] < 2):
            return None, None

        task_ids = data["task_id"].reshape(-1)
        batch_size = task_ids.shape[0]
        indices = torch.arange(batch_size, device=task_ids.device)
        best_perm = None
        best_mismatches = -1

        max_shift = min(batch_size, 8)
        for shift in range(1, max_shift):
            perm = torch.roll(indices, shifts=shift)
            mismatches = (task_ids[perm] != task_ids).sum().item()
            if mismatches > best_mismatches:
                best_perm = perm
                best_mismatches = mismatches

        for _ in range(4):
            perm = torch.randperm(batch_size, device=task_ids.device)
            mismatches = (task_ids[perm] != task_ids).sum().item()
            if mismatches > best_mismatches:
                best_perm = perm
                best_mismatches = mismatches

        if (best_perm is None) or (best_mismatches <= 0):
            return None, None

        valid_mask = task_ids[best_perm] != task_ids
        return task_emb[best_perm], valid_mask

    def _build_context(self, obs_summary, obs_tokens, task_emb, traj_gt, train_mode: bool):
        task_token = task_emb.unsqueeze(1)
        context_tokens = [task_token, obs_tokens]

        traj_loss = None
        traj_tokens = None
        if self.traj_encoder is not None:
            if train_mode and traj_gt is None:
                if train_mode:
                    raise KeyError("Trajectory conditioning enabled, but `traj` not found in batch.")
            if (not train_mode) and (traj_gt is None) and (self.traj_predictor is None):
                raise KeyError(
                    "Trajectory conditioning enabled, but `traj` not found in batch. "
                    "For inference, provide `traj_predictor` so trajectories can be predicted."
                )
            traj_tokens, traj_loss = self._get_traj_tokens_and_loss(
                obs_emb=obs_summary, task_emb=task_emb, traj_gt=traj_gt, train_mode=train_mode
            )
            context_tokens.append(traj_tokens)

        context = torch.cat(context_tokens, dim=1)
        return context, traj_tokens, traj_loss

    def get_optimizers(self):
        if self.stage == 0:
            decay, no_decay = TensorUtils.separate_no_decay(self.autoencoder)
            optimizers = [
                self.optimizer_factory(params=decay),
                self.optimizer_factory(params=no_decay, weight_decay=0.)
            ]
            return optimizers
        elif self.stage == 1:
            decay, no_decay = TensorUtils.separate_no_decay(self, 
                                                            name_blacklist=('autoencoder',))
            optimizers = [
                self.optimizer_factory(params=decay),
                self.optimizer_factory(params=no_decay, weight_decay=0.)
            ]
            return optimizers
        elif self.stage == 2:
            decay, no_decay = TensorUtils.separate_no_decay(self, 
                                                            name_blacklist=('autoencoder',))
            decoder_decay, decoder_no_decay = TensorUtils.separate_no_decay(self.autoencoder.decoder)
            optimizers = [
                self.optimizer_factory(params=itertools.chain(decay, decoder_decay)),
                self.optimizer_factory(params=itertools.chain(no_decay, decoder_no_decay), weight_decay=0.)
            ]
            return optimizers

    def _get_traj_tokens_and_loss(self, obs_emb, task_emb, traj_gt, train_mode: bool):
        """
        Args:
            obs_emb: (B, T_obs, E)
            task_emb: (B, E)
            traj_gt: (B, T_traj, D)
        Returns:
            traj_tokens: (B, T_traj, E)
            traj_loss: scalar tensor
        """
        if self.traj_encoder is None:
            return None, None

        pred_traj = None
        need_pred = (self.traj_predictor is not None) and (
            (not train_mode) or (self.traj_loss_scale > 0.0) or (self.traj_pred_in_train_prob > 0.0)
        )
        if need_pred:
            pred_traj = self.traj_predictor(task_emb, obs_emb)

        # Choose what to condition on
        use_pred_for_context = (not train_mode) or (
            train_mode
            and pred_traj is not None
            and (torch.rand((), device=obs_emb.device) < self.traj_pred_in_train_prob)
        )

        if use_pred_for_context:
            traj_for_context = pred_traj
            if traj_for_context is None:
                raise ValueError("Trajectory predictor is required for inference conditioning.")
        else:
            traj_for_context = traj_gt
            if train_mode and self.traj_noise_std > 0.0:
                traj_for_context = traj_for_context + torch.randn_like(traj_for_context) * self.traj_noise_std

        traj_tokens = self.traj_encoder(traj_for_context)

        traj_loss = None
        if train_mode and (pred_traj is not None) and (self.traj_loss_scale > 0.0):
            traj_loss = self._traj_loss_fn(pred_traj, traj_gt)

        return traj_tokens, traj_loss

    def get_context(self, data, train_mode: bool):
        obs_emb = self.obs_encode(data)
        obs_summary, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        traj_gt = data["traj"] if "traj" in data else None
        context, _, _ = self._build_context(
            obs_summary=obs_summary,
            obs_tokens=obs_tokens,
            task_emb=task_emb,
            traj_gt=traj_gt,
            train_mode=train_mode,
        )
        return context

    def compute_loss(self, data):
        if self.stage == 0:
            return self.compute_autoencoder_loss(data)
        elif self.stage == 1:
            return self.compute_prior_loss(data)
        elif self.stage == 2:
            return self.compute_prior_loss(data)

    def compute_autoencoder_loss(self, data):
        pred, pp, pp_sample, aux_loss, _ = self.autoencoder(data["actions"])
        recon_loss = self.loss(pred, data["actions"])
        loss = recon_loss + aux_loss.sum()
            
        info = {
            'loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'aux_loss': aux_loss.sum().item(),
            'pp': pp.item(),
            'pp_sample': pp_sample.item(),
        }
        return loss, info

    def decode_indices_to_actions(self, indices, context=None):
        coarse_actions = self.autoencoder.decode_actions(indices)
        if self.action_refiner is None:
            return coarse_actions
        if context is None:
            raise ValueError("`context` is required when action_refiner is enabled.")
        refined_actions, _ = self.action_refiner(coarse_actions, context)
        return refined_actions

    def _is_levelwise_prior(self) -> bool:
        return getattr(self.policy_prior, "prediction_mode", "packed") == "level"

    def _packed_to_level_indices(self, packed_indices: torch.Tensor) -> torch.Tensor:
        if not hasattr(self.autoencoder, "indices_to_level_indices"):
            raise NotImplementedError("Level-wise prior requires autoencoder.indices_to_level_indices.")
        return self.autoencoder.indices_to_level_indices(packed_indices).long()

    def _level_to_packed_indices(self, level_indices: torch.Tensor) -> torch.Tensor:
        if hasattr(self.autoencoder, "level_indices_to_indices"):
            return self.autoencoder.level_indices_to_indices(level_indices).long()
        if self.quantizer_levels is None:
            raise NotImplementedError("Level-wise prior requires quantizer levels to pack predictions.")
        basis = torch.cumprod(
            torch.tensor([1] + self.quantizer_levels[:-1], device=level_indices.device, dtype=torch.long),
            dim=0,
        )
        return (level_indices.long() * basis).sum(dim=-1).long()

    def prior_nll(self, logits, packed_targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        if not self._is_levelwise_prior():
            valid_logits = logits[:, :, : self.codebook_size]
            losses = F.cross_entropy(
                valid_logits.reshape(-1, valid_logits.size(-1)),
                packed_targets.reshape(-1),
                reduction="none",
            ).view_as(packed_targets)
        else:
            target_levels = self._packed_to_level_indices(packed_targets)
            per_level_losses = []
            for dim, dim_logits in enumerate(logits):
                dim_target = target_levels[:, :, dim]
                dim_loss = F.cross_entropy(
                    dim_logits.reshape(-1, dim_logits.size(-1)),
                    dim_target.reshape(-1),
                    reduction="none",
                ).view_as(dim_target)
                per_level_losses.append(dim_loss)
            losses = torch.stack(per_level_losses, dim=-1).sum(dim=-1)

        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.mean()
        raise ValueError(f"Unsupported reduction: {reduction}")

    def prior_greedy_indices_from_logits(self, logits) -> torch.Tensor:
        if hasattr(self.policy_prior, "greedy_indices_from_logits"):
            return self.policy_prior.greedy_indices_from_logits(logits).long()
        return torch.argmax(logits[:, :, : self.codebook_size], dim=-1)

    def prior_sample_indices_from_logits(self, logits) -> torch.Tensor:
        if hasattr(self.policy_prior, "sample_indices_from_logits"):
            return self.policy_prior.sample_indices_from_logits(logits).long()
        probs = torch.softmax(logits[:, :, : self.codebook_size], dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1)
        return sampled.view(logits.shape[0], logits.shape[1]).long()

    def prior_packed_probs(self, logits) -> torch.Tensor:
        if not self._is_levelwise_prior():
            return torch.softmax(logits[:, :, : self.codebook_size], dim=-1)

        level_probs = [torch.softmax(dim_logits, dim=-1) for dim_logits in logits]
        packed_vocab = torch.arange(self.codebook_size, device=level_probs[0].device, dtype=torch.long)
        packed_levels = self._packed_to_level_indices(packed_vocab)

        batch_size, token_len = level_probs[0].shape[:2]
        packed_probs = torch.ones(
            (batch_size, token_len, self.codebook_size),
            device=level_probs[0].device,
            dtype=level_probs[0].dtype,
        )
        for dim, dim_probs in enumerate(level_probs):
            gather_idx = packed_levels[:, dim].view(1, 1, -1).expand(batch_size, token_len, -1)
            packed_probs = packed_probs * dim_probs.gather(-1, gather_idx)
        return packed_probs

    def compute_prior_loss(self, data):
        data = self.preprocess_input(data, train_mode=True)
        with torch.no_grad():
            indices = self.autoencoder.get_indices(data["actions"]).long()
        obs_emb = self.obs_encode(data)
        obs_summary, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        traj_gt = data["traj"] if "traj" in data else None
        context, traj_tokens, traj_loss = self._build_context(
            obs_summary=obs_summary,
            obs_tokens=obs_tokens,
            task_emb=task_emb,
            traj_gt=traj_gt,
            train_mode=True,
        )
        start_tokens = (torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token)
        x = torch.cat([start_tokens, indices[:,:-1]], dim=1)
        targets = indices.clone()
        logits = self.policy_prior(x, context)
        prior_loss = self.prior_nll(logits, targets, reduction="mean")
        task_contrastive_loss = torch.tensor(0.0, device=self.device)
        action_refiner_loss = torch.tensor(0.0, device=self.device)

        if self.task_contrastive_weight > 0.0:
            swapped_task_emb, valid_swap_mask = self._sample_task_swap(data, task_emb)
            if swapped_task_emb is not None:
                swapped_context_tokens = [swapped_task_emb.unsqueeze(1), obs_tokens]
                if traj_tokens is not None:
                    swapped_context_tokens.append(traj_tokens)
                swapped_context = torch.cat(swapped_context_tokens, dim=1)
                swapped_logits = self.policy_prior(x, swapped_context)

                token_nll = self.prior_nll(logits, targets, reduction="none")
                swapped_token_nll = self.prior_nll(swapped_logits, targets, reduction="none")

                per_sample_true_nll = token_nll.mean(dim=1)
                per_sample_swapped_nll = swapped_token_nll.mean(dim=1)
                margin_gap = per_sample_swapped_nll - per_sample_true_nll
                task_contrastive_loss = F.relu(
                    self.task_contrastive_margin - margin_gap[valid_swap_mask]
                ).mean()
        
        with torch.no_grad():
            sampled_indices = self.prior_sample_indices_from_logits(logits)
            greedy_indices = self.prior_greedy_indices_from_logits(logits)
        
        pred_actions = self.autoencoder.decode_actions(sampled_indices)
        l1_loss = self.loss(pred_actions, data["actions"])
        if self.action_refiner is not None and self.action_refiner_loss_scale > 0.0:
            refined_actions = self.decode_indices_to_actions(greedy_indices, context=context)
            action_refiner_loss = self.loss(refined_actions, data["actions"])

        total_loss = (
            prior_loss
            + self.l1_loss_scale * l1_loss
            + self.action_refiner_loss_scale * action_refiner_loss
            + self.task_contrastive_weight * task_contrastive_loss
        )
        if (traj_loss is not None) and (self.traj_loss_scale > 0.0):
            total_loss = total_loss + self.traj_loss_scale * traj_loss
        info = {
            'loss': total_loss.item(),
            'nll_loss': prior_loss.item(),
            'l1_loss': l1_loss.item(),
            'action_refiner_loss': action_refiner_loss.item(),
            'task_contrastive_loss': task_contrastive_loss.item(),
        }
        if traj_loss is not None:
            info['traj_loss'] = traj_loss.item()
        return total_loss, info

    def sample_actions(self, data):
        data = self.preprocess_input(data, train_mode=False)
        obs_emb = self.obs_encode(data)
        obs_summary, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        if self.traj_encoder is not None and self.traj_predictor is None:
            raise ValueError("traj_predictor must be provided when traj conditioning is enabled.")
        context, _, _ = self._build_context(
            obs_summary=obs_summary,
            obs_tokens=obs_tokens,
            task_emb=task_emb,
            traj_gt=data.get("traj", None),
            train_mode=False,
        )
        sampled_indices = self.policy_prior.get_indices_top_k(context, self.codebook_size)
        pred_actions = self.decode_indices_to_actions(sampled_indices, context=context)
        pred_actions = pred_actions.permute(1,0,2)
        return pred_actions.detach().cpu().numpy()
