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
                 traj_encoder=None,
                 traj_predictor=None,
                 traj_noise_std: float = 0.0,
                 traj_loss_scale: float = 0.0,
                 traj_pred_in_train_prob: float = 0.0,
                 **kwargs
                 ):
        super().__init__(**kwargs)
        self.autoencoder = autoencoder
        self.policy_prior = policy_prior
        self.stage = stage

        self.start_token = self.policy_prior.start_token
        self.l1_loss_scale = l1_loss_scale if stage == 2 else 0
        self.codebook_size = np.array(autoencoder.fsq_level).prod()
        
        self.loss = loss_fn

        self.traj_encoder = traj_encoder
        self.traj_predictor = traj_predictor
        self.traj_noise_std = float(traj_noise_std)
        self.traj_loss_scale = float(traj_loss_scale)
        self.traj_pred_in_train_prob = float(traj_pred_in_train_prob)
        self._traj_loss_fn = nn.MSELoss()
        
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
        task_emb = self.get_task_emb(data)
        task_token = task_emb.unsqueeze(1)
        context_tokens = [task_token, obs_emb]

        if self.traj_encoder is not None:
            if "traj" not in data:
                if train_mode:
                    raise KeyError("Trajectory conditioning enabled, but `traj` not found in batch.")
                raise KeyError(
                    "Trajectory conditioning enabled, but `traj` not found in batch. "
                    "For inference, provide `traj_predictor` so trajectories can be predicted."
                )
            traj_gt = data["traj"]
            traj_tokens, _ = self._get_traj_tokens_and_loss(
                obs_emb=obs_emb, task_emb=task_emb, traj_gt=traj_gt, train_mode=train_mode
            )
            context_tokens.append(traj_tokens)

        context = torch.cat(context_tokens, dim=1)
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
        if self.autoencoder.vq_type == 'vq':
            loss = recon_loss + aux_loss
        else:
            loss = recon_loss
            
        info = {
            'loss': loss.item(),
            'recon_loss': recon_loss.item(),
            'aux_loss': aux_loss.sum().item(),
            'pp': pp.item(),
            'pp_sample': pp_sample.item(),
        }
        return loss, info

    def compute_prior_loss(self, data):
        data = self.preprocess_input(data, train_mode=True)
        with torch.no_grad():
            indices = self.autoencoder.get_indices(data["actions"]).long()
        obs_emb = self.obs_encode(data)
        task_emb = self.get_task_emb(data)

        task_token = task_emb.unsqueeze(1)
        context_tokens = [task_token, obs_emb]

        traj_loss = None
        if self.traj_encoder is not None:
            if "traj" not in data:
                raise KeyError("Trajectory conditioning enabled, but `traj` not found in batch.")
            traj_gt = data["traj"]
            traj_tokens, traj_loss = self._get_traj_tokens_and_loss(
                obs_emb=obs_emb, task_emb=task_emb, traj_gt=traj_gt, train_mode=True
            )
            context_tokens.append(traj_tokens)

        context = torch.cat(context_tokens, dim=1)
        start_tokens = (torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token)
        x = torch.cat([start_tokens, indices[:,:-1]], dim=1)
        targets = indices.clone()
        logits = self.policy_prior(x, context)
        prior_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        with torch.no_grad():
            logits = logits[:,:,:self.codebook_size]
            probs = torch.softmax(logits, dim=-1)
            sampled_indices = torch.multinomial(probs.view(-1,logits.shape[-1]),1)
            sampled_indices = sampled_indices.view(-1,logits.shape[1])
        
        pred_actions = self.autoencoder.decode_actions(sampled_indices)
        l1_loss = self.loss(pred_actions, data["actions"])
        total_loss = prior_loss + self.l1_loss_scale * l1_loss
        if (traj_loss is not None) and (self.traj_loss_scale > 0.0):
            total_loss = total_loss + self.traj_loss_scale * traj_loss
        info = {
            'loss': total_loss.item(),
            'nll_loss': prior_loss.item(),
            'l1_loss': l1_loss.item()
        }
        if traj_loss is not None:
            info['traj_loss'] = traj_loss.item()
        return total_loss, info

    def sample_actions(self, data):
        data = self.preprocess_input(data, train_mode=False)
        obs_emb = self.obs_encode(data)
        task_emb = self.get_task_emb(data)

        task_token = task_emb.unsqueeze(1)
        context_tokens = [task_token, obs_emb]

        if self.traj_encoder is not None:
            if self.traj_predictor is None:
                raise ValueError("traj_predictor must be provided when traj conditioning is enabled.")
            pred_traj = self.traj_predictor(task_emb, obs_emb)
            traj_tokens = self.traj_encoder(pred_traj)
            context_tokens.append(traj_tokens)

        context = torch.cat(context_tokens, dim=1)
        sampled_indices = self.policy_prior.get_indices_top_k(context, self.codebook_size)
        pred_actions = self.autoencoder.decode_actions(sampled_indices)
        pred_actions = pred_actions.permute(1,0,2)
        return pred_actions.detach().cpu().numpy()
