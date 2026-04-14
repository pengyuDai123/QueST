import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
# from quest.modules.v1 import *
import quest.utils.tensor_utils as TensorUtils
from quest.utils.utils import map_tensor_to_device
import quest.utils.obs_utils as ObsUtils
import einops

from abc import ABC, abstractmethod

class Policy(nn.Module, ABC):
    '''
    Super class with some basic functionality and functions we expect
    from all policy classes in our training loop
    '''

    def __init__(self, 
                 image_encoder_factory,
                 lowdim_encoder_factory,
                 aug_factory,
                 optimizer_factory,
                 scheduler_factory,
                 embed_dim,
                 obs_reduction,
                 shape_meta,
                 device,
                 ):
        super().__init__()

        self.use_augmentation = aug_factory is not None
        self.obs_reduction = obs_reduction
        self.shape_meta = shape_meta
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        self.device = device
        total_obs_channels = 0
        self._obs_feature_dims = []

        do_image = image_encoder_factory is not None
        do_lowdim = lowdim_encoder_factory is not None

        # observation encoders
        self.image_encoders = {}
        if do_image and shape_meta['observation']['rgb'] is not None:
            for name, shape in shape_meta["observation"]['rgb'].items():
                shape_in = list(shape)
                encoder = image_encoder_factory(shape_in)
                total_obs_channels += encoder.out_channels
                if obs_reduction == 'stack' and encoder.out_channels != embed_dim:
                    encoder = nn.Sequential(
                        encoder,
                        nn.ReLU(),
                        nn.Linear(encoder.out_channels, embed_dim)
                    )
                self.image_encoders[name] = encoder
                self._obs_feature_dims.append((name, "image", encoder.out_channels))
            self.image_encoders = nn.ModuleDict(self.image_encoders)
        
        self.lowdim_encoders = {}
        if do_lowdim and shape_meta['observation']['lowdim'] is not None:
            for name, shape in shape_meta['observation']['lowdim'].items():
                encoder = lowdim_encoder_factory(shape)
                total_obs_channels += encoder.out_channels
                if obs_reduction == 'stack' and encoder.out_channels != embed_dim:
                    encoder = nn.Sequential(
                        encoder,
                        nn.ReLU(),
                        nn.Linear(encoder.out_channels, embed_dim)
                    )
                self.lowdim_encoders[name] = encoder
                self._obs_feature_dims.append((name, "lowdim", encoder.out_channels))
            self.lowdim_encoders = nn.ModuleDict(self.lowdim_encoders)

        if obs_reduction in ('cat', 'cat_tokens', 'cat_tokens_no_summary', 'cat_tokens_lowdim_summary'):
            self.obs_proj = nn.Linear(total_obs_channels, embed_dim)
        else: self.obs_proj = None
        
        if self.use_augmentation:
            self.aug = aug_factory(shape_meta=shape_meta)

        if shape_meta.task.type == "onehot":
            self.task_encoder = nn.Embedding(
                num_embeddings=shape_meta.task.n_tasks,
                embedding_dim=embed_dim
            )
        else:
            self.task_encoder = nn.Linear(shape_meta.task.dim, embed_dim)

        self.device = device
        self.clear_modality_ablation()

    def clear_modality_ablation(self):
        self._ablate_image_modalities = set()
        self._ablate_lowdim_modalities = set()
        self._ablate_task = False

    def set_modality_ablation(self, image_modalities=None, lowdim_modalities=None, ablate_task=False):
        def _normalize(modalities):
            if modalities is None:
                return set()
            if isinstance(modalities, str):
                modalities = [modalities]
            normalized = {str(modality) for modality in modalities}
            if "all" in normalized:
                return {"all"}
            return normalized

        self._ablate_image_modalities = _normalize(image_modalities)
        self._ablate_lowdim_modalities = _normalize(lowdim_modalities)
        self._ablate_task = bool(ablate_task)

    def _should_ablate(self, modality_name, modality_type):
        if modality_type == "image":
            ablated = self._ablate_image_modalities
        elif modality_type == "lowdim":
            ablated = self._ablate_lowdim_modalities
        else:
            raise ValueError(f"Unknown modality_type: {modality_type}")
        return "all" in ablated or modality_name in ablated

    @abstractmethod
    def compute_loss(self, data):
        raise NotImplementedError('Implement in subclass')

    def get_optimizers(self):
        decay, no_decay = TensorUtils.separate_no_decay(self)
        optimizers = [
            self.optimizer_factory(params=decay),
            self.optimizer_factory(params=no_decay, weight_decay=0.)
        ]
        return optimizers

    def get_schedulers(self, optimizers):
        if self.scheduler_factory is None:
            return []
        else:
            return [self.scheduler_factory(optimizer=optimizer) for optimizer in optimizers]
    
    def preprocess_input(self, data, train_mode=True):
        for key in self.image_encoders:
            for obs_key in ('obs', 'next_obs'):
                if obs_key in data:
                    x = TensorUtils.to_float(data[obs_key][key])
                    x = x / 255.
                    x = torch.clip(x, 0, 1)
                    data[obs_key][key] = x
        if train_mode and self.use_augmentation:
            data = self.aug(data)
        return data

    def _encode_observation_modalities(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = [], []
        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            if self._should_ablate(img_name, "image"):
                x = torch.zeros_like(x)
            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
            B, T, C, H, W = x.shape
            e = self.image_encoders[img_name](
                x.reshape(B * T, C, H, W),
            )
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append((img_name, e))

        for lowdim_name in self.lowdim_encoders.keys():
            x = data[obs_key][lowdim_name]
            if self._should_ablate(lowdim_name, "lowdim"):
                x = torch.zeros_like(x)
            lowdim_encodings.append((lowdim_name, self.lowdim_encoders[lowdim_name](x)))

        return img_encodings, lowdim_encodings

    def obs_encode_modality_tokens(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = self._encode_observation_modalities(data, hwc=hwc, obs_key=obs_key)
        if self.obs_proj is None:
            raise ValueError("obs_encode_modality_tokens requires obs_proj to be defined.")

        modality_tokens = {"image": {}, "lowdim": {}}
        start = 0
        for name, encoding in img_encodings:
            end = start + encoding.shape[-1]
            weight = self.obs_proj.weight[:, start:end]
            modality_tokens["image"][name] = F.linear(encoding, weight, bias=None)
            start = end
        for name, encoding in lowdim_encodings:
            end = start + encoding.shape[-1]
            weight = self.obs_proj.weight[:, start:end]
            modality_tokens["lowdim"][name] = F.linear(encoding, weight, bias=None)
            start = end
        return modality_tokens

    def obs_encode(self, data, hwc=False, obs_key='obs'):
        ### 1. encode image
        img_pairs, lowdim_pairs = self._encode_observation_modalities(data, hwc=hwc, obs_key=obs_key)
        img_encodings = [encoding for _, encoding in img_pairs]
        lowdim_encodings = [encoding for _, encoding in lowdim_pairs]

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.cat(encoded, -1)  # (B, T, H_all)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'cat_tokens':
            encoded = img_encodings + lowdim_encodings
            encoded_cat = torch.cat(encoded, -1)
            summary_token = self.obs_proj(encoded_cat)
            token_list = [summary_token]
            start = 0
            for modality_encoding in encoded:
                end = start + modality_encoding.shape[-1]
                weight = self.obs_proj.weight[:, start:end]
                token = F.linear(modality_encoding, weight, bias=None)
                token_list.append(token)
                start = end
            obs_emb = torch.stack(token_list, dim=2)
        elif self.obs_reduction == 'cat_tokens_no_summary':
            encoded = img_encodings + lowdim_encodings
            token_list = []
            start = 0
            for modality_encoding in encoded:
                end = start + modality_encoding.shape[-1]
                weight = self.obs_proj.weight[:, start:end]
                token = F.linear(modality_encoding, weight, bias=None)
                token_list.append(token)
                start = end
            obs_emb = torch.stack(token_list, dim=2)
        elif self.obs_reduction == 'cat_tokens_lowdim_summary':
            token_list = []
            start = 0
            for modality_encoding in img_encodings:
                end = start + modality_encoding.shape[-1]
                weight = self.obs_proj.weight[:, start:end]
                token = F.linear(modality_encoding, weight, bias=None)
                token_list.append(token)
                start = end

            if len(lowdim_encodings) > 0:
                lowdim_cat = torch.cat(lowdim_encodings, dim=-1)
                if start > 0:
                    zeros = torch.zeros(
                        *lowdim_cat.shape[:-1],
                        start,
                        device=lowdim_cat.device,
                        dtype=lowdim_cat.dtype,
                    )
                    lowdim_input = torch.cat([zeros, lowdim_cat], dim=-1)
                else:
                    lowdim_input = lowdim_cat
                lowdim_summary = self.obs_proj(lowdim_input)
                token_list = [lowdim_summary] + token_list

            if len(token_list) == 0:
                raise ValueError("cat_tokens_lowdim_summary requires at least one observation modality.")
            obs_emb = torch.stack(token_list, dim=2)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb

    def reset(self):
        return

    def get_task_emb(self, data):
        if "task_emb" in data:
            task_emb = self.task_encoder(data["task_emb"])
        else:
            task_emb = self.task_encoder(data["task_id"])
        if self._ablate_task:
            task_emb = torch.zeros_like(task_emb)
        return task_emb
    
    def get_action(self, obs, task_id, task_emb=None):
        self.eval()
        for key, value in obs.items():
            if key in self.image_encoders:
                value = ObsUtils.process_frame(value, channel_dim=3)
            obs[key] = torch.tensor(value)
        batch = {}
        batch["obs"] = obs
        if task_emb is not None:
            batch["task_emb"] = task_emb
        else:
            batch["task_id"] = torch.tensor([task_id], dtype=torch.long)
        batch = map_tensor_to_device(batch, self.device)
        with torch.no_grad():
            action = self.sample_actions(batch)
        return action
        
    def preprocess_dataset(self, dataset, use_tqdm=True):
        return

    @abstractmethod
    def sample_actions(self, obs):
        raise NotImplementedError('Implement in subclass')


class ChunkPolicy(Policy):
    '''
    Super class for policies which predict chunks of actions
    '''
    def __init__(self, 
                 action_horizon,
                 **kwargs):
        super().__init__(**kwargs)

        self.action_horizon = action_horizon
        self.action_queue = None


    def reset(self):
        self.action_queue = deque(maxlen=self.action_horizon)
    
    def get_action(self, obs, task_id, task_emb=None):
        assert self.action_queue is not None, "you need to call policy.reset() before getting actions"

        self.eval()
        if len(self.action_queue) == 0:
            for key, value in obs.items():
                if key in self.image_encoders:
                    value = ObsUtils.process_frame(value, channel_dim=3)
                elif key in self.lowdim_encoders:
                    value = TensorUtils.to_float(value) # from double to float
                obs[key] = torch.tensor(value)
            batch = {}
            batch["obs"] = obs
            if task_emb is not None:
                batch["task_emb"] = task_emb
            else:
                batch["task_id"] = torch.tensor([task_id], dtype=torch.long)
            batch = map_tensor_to_device(batch, self.device)
            with torch.no_grad():
                actions = self.sample_actions(batch)
                self.action_queue.extend(actions[:self.action_horizon])
        action = self.action_queue.popleft()
        return action
    
    @abstractmethod
    def sample_actions(self, obs):
        raise NotImplementedError('Implement in subclass')
