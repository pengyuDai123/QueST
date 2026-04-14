import torch
import torch.nn.functional as F
import numpy as np
import quest.utils.tensor_utils as TensorUtils
import quest.utils.utils as utils
import itertools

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
                 task_contrastive_weight: float = 0.0,
                 task_contrastive_margin: float = 0.0,
                 level_soft_target_sigma: float = 0.0,
                 level_soft_target_weight: float = 1.0,
                 level_neighbor_smoothing: float = 0.0,
                 level_ordinal_loss_weight: float = 0.0,
                 level_contrastive_weight: float = 0.0,
                 level_contrastive_temperature: float = 0.1,
                 level_contrastive_pos_hamming: int = 1,
                 level_contrastive_neg_hamming: int = 3,
                 generation=None,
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

        self.task_contrastive_weight = float(task_contrastive_weight)
        self.task_contrastive_margin = float(task_contrastive_margin)
        self.level_soft_target_sigma = float(level_soft_target_sigma)
        self.level_soft_target_weight = float(level_soft_target_weight)
        self.level_neighbor_smoothing = float(level_neighbor_smoothing)
        self.level_ordinal_loss_weight = float(level_ordinal_loss_weight)
        self.level_contrastive_weight = float(level_contrastive_weight)
        self.level_contrastive_temperature = float(level_contrastive_temperature)
        self.level_contrastive_pos_hamming = int(level_contrastive_pos_hamming)
        self.level_contrastive_neg_hamming = int(level_contrastive_neg_hamming)
        self._last_generation_diagnostics = None
        self.generation_cfg = generation
        self._apply_generation_config()

    def reset(self):
        super().reset()
        self.clear_generation_diagnostics()

    def clear_generation_diagnostics(self):
        self._last_generation_diagnostics = None
        if hasattr(self.policy_prior, "clear_generation_diagnostics"):
            self.policy_prior.clear_generation_diagnostics()

    def load_state_dict(self, state_dict, strict: bool = True):
        incompatible = super().load_state_dict(state_dict, strict=False)
        if not strict:
            return incompatible

        missing_keys = [
            key
            for key in incompatible.missing_keys
            if not (
                key.startswith("policy_prior.learnable_tgca_")
                or ".tgca_adapter." in key
            )
        ]
        unexpected_keys = list(incompatible.unexpected_keys)
        if len(missing_keys) > 0 or len(unexpected_keys) > 0:
            error_msgs = []
            if len(missing_keys) > 0:
                error_msgs.append(f"Missing key(s) in state_dict: {missing_keys}")
            if len(unexpected_keys) > 0:
                error_msgs.append(f"Unexpected key(s) in state_dict: {unexpected_keys}")
            raise RuntimeError(
                "Error(s) in loading state_dict for {}:\n\t{}".format(
                    self.__class__.__name__,
                    "\n\t".join(error_msgs),
                )
            )
        return incompatible

    def _apply_generation_config(self):
        if self.generation_cfg is None:
            return
        utils.apply_generation_settings(self.policy_prior, self.generation_cfg)

    def pop_last_generation_diagnostics(self):
        diagnostics = self._last_generation_diagnostics
        self._last_generation_diagnostics = None
        return diagnostics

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

    def _build_context(self, obs_tokens, task_emb):
        task_token = task_emb.unsqueeze(1)
        context = torch.cat([task_token, obs_tokens], dim=1)
        return context

    @staticmethod
    def _mean_token_dict(token_dict):
        if len(token_dict) == 0:
            return None
        stacked = torch.stack(list(token_dict.values()), dim=2)
        return stacked.mean(dim=2)

    def _build_tgca_condition(self, data, task_emb):
        modality_tokens = self.obs_encode_modality_tokens(data)
        visual_summary = self._mean_token_dict(modality_tokens["image"])
        state_summary = self._mean_token_dict(modality_tokens["lowdim"])
        return {
            "task_summary": task_emb,
            "visual_summary": visual_summary,
            "state_summary": state_summary,
        }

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

    def get_context(self, data, train_mode: bool):
        obs_emb = self.obs_encode(data)
        _, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        context = self._build_context(obs_tokens=obs_tokens, task_emb=task_emb)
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

    @staticmethod
    def _soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_targets * log_probs).sum(dim=-1)

    def _level_soft_targets(self, dim_target: torch.Tensor, num_classes: int) -> torch.Tensor:
        if self.level_soft_target_sigma <= 0.0:
            raise ValueError("level_soft_target_sigma must be positive when soft targets are enabled.")
        class_positions = torch.arange(num_classes, device=dim_target.device, dtype=torch.float32)
        distances = class_positions.view(1, 1, -1) - dim_target.unsqueeze(-1).float()
        weights = torch.exp(-(distances ** 2) / (2.0 * (self.level_soft_target_sigma ** 2)))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return weights

    def _neighbor_smoothed_targets(self, dim_target: torch.Tensor, num_classes: int) -> torch.Tensor:
        if self.level_neighbor_smoothing <= 0.0:
            raise ValueError("level_neighbor_smoothing must be positive when neighbor smoothing is enabled.")
        smoothing = min(max(self.level_neighbor_smoothing, 0.0), 0.5)
        targets = F.one_hot(dim_target, num_classes=num_classes).float()
        neighbor_mass = smoothing / 2.0

        left_idx = (dim_target - 1).clamp(min=0)
        right_idx = (dim_target + 1).clamp(max=num_classes - 1)
        valid_left = (dim_target > 0).float()
        valid_right = (dim_target < (num_classes - 1)).float()

        targets.scatter_add_(-1, left_idx.unsqueeze(-1), (neighbor_mass * valid_left).unsqueeze(-1))
        targets.scatter_add_(-1, right_idx.unsqueeze(-1), (neighbor_mass * valid_right).unsqueeze(-1))
        targets.scatter_add_(
            -1,
            dim_target.unsqueeze(-1),
            (-(neighbor_mass * valid_left) - (neighbor_mass * valid_right)).unsqueeze(-1),
        )
        targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return targets

    def _level_soft_loss(self, dim_logits: torch.Tensor, dim_target: torch.Tensor) -> torch.Tensor:
        if self.level_soft_target_sigma > 0.0:
            soft_targets = self._level_soft_targets(dim_target, dim_logits.size(-1))
            return self._soft_cross_entropy(dim_logits, soft_targets)
        if self.level_neighbor_smoothing > 0.0:
            soft_targets = self._neighbor_smoothed_targets(dim_target, dim_logits.size(-1))
            return self._soft_cross_entropy(dim_logits, soft_targets)
        return None

    def _level_ordinal_loss(self, dim_logits: torch.Tensor, dim_target: torch.Tensor) -> torch.Tensor:
        if self.level_ordinal_loss_weight <= 0.0:
            return torch.zeros_like(dim_target, dtype=dim_logits.dtype)
        probs = torch.softmax(dim_logits, dim=-1)
        class_positions = torch.arange(dim_logits.size(-1), device=dim_logits.device, dtype=dim_logits.dtype)
        expected_index = (probs * class_positions.view(1, 1, -1)).sum(dim=-1)
        return torch.abs(expected_index - dim_target.float()) * self.level_ordinal_loss_weight

    def _level_dim_loss(self, dim_logits: torch.Tensor, dim_target: torch.Tensor) -> torch.Tensor:
        hard_loss = F.cross_entropy(
            dim_logits.reshape(-1, dim_logits.size(-1)),
            dim_target.reshape(-1),
            reduction="none",
        ).view_as(dim_target)
        soft_loss = self._level_soft_loss(dim_logits, dim_target)
        if soft_loss is None:
            total_loss = hard_loss
        else:
            mix_weight = min(max(self.level_soft_target_weight, 0.0), 1.0)
            total_loss = (1.0 - mix_weight) * hard_loss + mix_weight * soft_loss
        return total_loss + self._level_ordinal_loss(dim_logits, dim_target)

    def _level_contrastive_loss(self, hidden: torch.Tensor, packed_targets: torch.Tensor) -> torch.Tensor:
        if (not self._is_levelwise_prior()) or self.level_contrastive_weight <= 0.0:
            return torch.tensor(0.0, device=hidden.device)

        target_levels = self._packed_to_level_indices(packed_targets)
        features = F.normalize(hidden, dim=-1)
        token_losses = []
        temperature = max(self.level_contrastive_temperature, 1e-6)

        for token_idx in range(features.shape[1]):
            token_feats = features[:, token_idx, :]
            token_levels = target_levels[:, token_idx, :]
            pairwise_hamming = (token_levels.unsqueeze(1) != token_levels.unsqueeze(0)).sum(dim=-1)
            sim = token_feats @ token_feats.transpose(0, 1)
            sim = sim / temperature

            eye_mask = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
            pos_mask = (pairwise_hamming <= self.level_contrastive_pos_hamming) & (~eye_mask)
            neg_mask = pairwise_hamming >= self.level_contrastive_neg_hamming
            valid_mask = pos_mask | neg_mask

            for anchor_idx in range(sim.shape[0]):
                anchor_pos = pos_mask[anchor_idx]
                if not anchor_pos.any():
                    continue
                anchor_valid = valid_mask[anchor_idx]
                if not anchor_valid.any():
                    continue
                anchor_logits = sim[anchor_idx]
                denom = torch.logsumexp(anchor_logits[anchor_valid], dim=0)
                pos_logits = anchor_logits[anchor_pos]
                token_losses.append(-(pos_logits - denom).mean())

        if not token_losses:
            return torch.tensor(0.0, device=hidden.device)
        return torch.stack(token_losses).mean() * self.level_contrastive_weight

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
                dim_loss = self._level_dim_loss(dim_logits, dim_target)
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
        _, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        context = self._build_context(obs_tokens=obs_tokens, task_emb=task_emb)
        tgca_condition = self._build_tgca_condition(data, task_emb)
        start_tokens = (torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token)
        x = torch.cat([start_tokens, indices[:,:-1]], dim=1)
        targets = indices.clone()
        hidden_aux = {}
        hidden = self.policy_prior.encode_hidden(x, context, tgca_condition=tgca_condition, return_aux=True)
        if isinstance(hidden, tuple):
            hidden, hidden_aux = hidden
        head_aux = {}
        if hasattr(self.policy_prior, "output_from_hidden"):
            logits, head_aux = self.policy_prior.output_from_hidden(hidden, context, return_aux=True)
        elif hasattr(self.policy_prior, "head") and (self.policy_prior.head is not None):
            logits = self.policy_prior.head(hidden)
        else:
            logits = [head(hidden) for head in self.policy_prior.level_heads]
        if len(hidden_aux) > 0:
            if hasattr(self.policy_prior, "aggregate_auxiliary_dicts"):
                head_aux = self.policy_prior.aggregate_auxiliary_dicts([hidden_aux, head_aux])
            else:
                merged_aux = dict(hidden_aux)
                merged_aux.update(head_aux)
                head_aux = merged_aux
        prior_loss = self.prior_nll(logits, targets, reduction="mean")
        task_contrastive_loss = torch.tensor(0.0, device=self.device)
        action_refiner_loss = torch.tensor(0.0, device=self.device)
        level_contrastive_loss = self._level_contrastive_loss(hidden, targets)

        if self.task_contrastive_weight > 0.0:
            swapped_task_emb, valid_swap_mask = self._sample_task_swap(data, task_emb)
            if swapped_task_emb is not None:
                swapped_context_tokens = [swapped_task_emb.unsqueeze(1), obs_tokens]
                swapped_context = torch.cat(swapped_context_tokens, dim=1)
                swapped_tgca_condition = dict(tgca_condition)
                swapped_tgca_condition["task_summary"] = swapped_task_emb
                swapped_logits = self.policy_prior(x, swapped_context, tgca_condition=swapped_tgca_condition)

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

        router_aux_loss = torch.tensor(0.0, device=self.device)
        if len(head_aux) > 0:
            router_lb_weight = float(getattr(self.policy_prior, "router_load_balance_weight", 0.0))
            router_z_weight = float(getattr(self.policy_prior, "router_z_loss_weight", 0.0))
            basis_ortho_weight = float(getattr(self.policy_prior, "shared_basis_ortho_weight", 0.0))
            basis_scale_weight = float(getattr(self.policy_prior, "shared_basis_scale_weight", 0.0))
            if router_lb_weight > 0.0 and "load_balance_loss" in head_aux:
                router_aux_loss = router_aux_loss + router_lb_weight * head_aux["load_balance_loss"]
            if router_z_weight > 0.0 and "z_loss" in head_aux:
                router_aux_loss = router_aux_loss + router_z_weight * head_aux["z_loss"]
            if basis_ortho_weight > 0.0 and "basis_ortho_loss" in head_aux:
                router_aux_loss = router_aux_loss + basis_ortho_weight * head_aux["basis_ortho_loss"]
            if basis_scale_weight > 0.0 and "basis_scale_loss" in head_aux:
                router_aux_loss = router_aux_loss + basis_scale_weight * head_aux["basis_scale_loss"]

        total_loss = (
            prior_loss
            + self.l1_loss_scale * l1_loss
            + self.action_refiner_loss_scale * action_refiner_loss
            + self.task_contrastive_weight * task_contrastive_loss
            + level_contrastive_loss
            + router_aux_loss
        )
        info = {
            'loss': total_loss.item(),
            'nll_loss': prior_loss.item(),
            'l1_loss': l1_loss.item(),
            'action_refiner_loss': action_refiner_loss.item(),
            'task_contrastive_loss': task_contrastive_loss.item(),
            'level_contrastive_loss': level_contrastive_loss.item(),
            'router_aux_loss': router_aux_loss.item(),
        }
        if "router_entropy" in head_aux:
            info['router_entropy'] = float(head_aux["router_entropy"].item())
        if "basis_ortho_loss" in head_aux:
            info['basis_ortho_loss'] = float(head_aux["basis_ortho_loss"].item())
        if "basis_scale_loss" in head_aux:
            info['basis_scale_loss'] = float(head_aux["basis_scale_loss"].item())
        return total_loss, info

    def sample_actions(self, data):
        data = self.preprocess_input(data, train_mode=False)
        obs_emb = self.obs_encode(data)
        _, obs_tokens = self._split_obs_embeddings(obs_emb)
        task_emb = self.get_task_emb(data)
        context = self._build_context(obs_tokens=obs_tokens, task_emb=task_emb)
        tgca_condition = self._build_tgca_condition(data, task_emb)
        sampled_indices = self.policy_prior.get_indices_top_k(context, self.codebook_size, tgca_condition=tgca_condition)
        if hasattr(self.policy_prior, "pop_last_generation_diagnostics"):
            self._last_generation_diagnostics = self.policy_prior.pop_last_generation_diagnostics()
        else:
            self._last_generation_diagnostics = None
        pred_actions = self.decode_indices_to_actions(sampled_indices, context=context)
        pred_actions = pred_actions.permute(1,0,2)
        return pred_actions.detach().cpu().numpy()
