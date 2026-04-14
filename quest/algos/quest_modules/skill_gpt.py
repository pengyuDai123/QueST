from typing import Any, Dict, List, Optional, Sequence, Union

from torch import nn
import torch
import torch.nn.functional as F
import inspect
from positional_encodings.torch_encodings import PositionalEncoding1D, Summer

from quest.algos.quest_modules.custom_decoder import SkillGPTDecoderStack, SkillGPTTransformerBlock


TensorOrList = Union[torch.Tensor, List[torch.Tensor]]


class ResidualCurrentHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        residual_hidden_dim: int,
        residual_dropout: float,
    ):
        super().__init__()
        self.base = nn.Linear(input_dim, output_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.residual = nn.Sequential(
            nn.Linear(input_dim, residual_hidden_dim),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(residual_hidden_dim, output_dim),
        )
        self._reset_residual_branch()

    def _reset_residual_branch(self) -> None:
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.base(hidden) + self.residual(self.input_norm(hidden))


class RouterMoEHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int,
        expert_dropout: float,
        temperature: float,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.temperature = float(max(temperature, 1e-6))
        self.base = nn.Linear(input_dim, output_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.router = nn.Linear(input_dim, self.num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(expert_dropout),
                    nn.Linear(input_dim, output_dim),
                )
                for _ in range(self.num_experts)
            ]
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)

    def forward(self, hidden: torch.Tensor, return_aux: bool = False):
        normalized = self.input_norm(hidden)
        router_logits = self.router(normalized) / self.temperature
        router_probs = torch.softmax(router_logits, dim=-1)
        expert_outputs = torch.stack([expert(normalized) for expert in self.experts], dim=-2)
        mixed = torch.sum(router_probs.unsqueeze(-1) * expert_outputs, dim=-2)
        output = self.base(hidden) + mixed
        if not return_aux:
            return output
        mean_router_probs = router_probs.mean(dim=(0, 1))
        load_balance_loss = torch.sum(
            mean_router_probs * torch.log(mean_router_probs * self.num_experts + 1e-8)
        )
        z_loss = torch.mean(router_logits.pow(2))
        aux = {
            "router_probs_mean": mean_router_probs.detach(),
            "router_entropy": (-router_probs * torch.log(router_probs.clamp_min(1e-8))).sum(dim=-1).mean().detach(),
            "load_balance_loss": load_balance_loss,
            "z_loss": z_loss,
        }
        return output, aux


class SharedBasisRouterMoEHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int,
        expert_dropout: float,
        temperature: float,
        basis_rank: int,
        basis_init_std: float,
        freeze_expert_skeleton: bool,
        freeze_base: bool,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.temperature = float(max(temperature, 1e-6))
        self.basis_rank = int(max(1, basis_rank))
        self.basis_init_std = float(max(basis_init_std, 1e-6))
        self.freeze_expert_skeleton = bool(freeze_expert_skeleton)
        self.freeze_base = bool(freeze_base)

        self.base = nn.Linear(input_dim, output_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.router = nn.Linear(input_dim, self.num_experts)
        self.expert_dropout = nn.Dropout(expert_dropout)

        self.expert_weight = nn.Parameter(torch.zeros(self.num_experts, output_dim, input_dim))
        self.expert_bias = nn.Parameter(torch.zeros(self.num_experts, output_dim))
        self.shared_u = nn.Parameter(torch.empty(output_dim, self.basis_rank))
        self.shared_v = nn.Parameter(torch.empty(input_dim, self.basis_rank))
        self.expert_scales = nn.Parameter(torch.zeros(self.num_experts, self.basis_rank))
        self._reset_parameters()
        if self.freeze_expert_skeleton:
            self.expert_weight.requires_grad_(False)
            self.expert_bias.requires_grad_(False)
        if self.freeze_base:
            self.base.weight.requires_grad_(False)
            self.base.bias.requires_grad_(False)

    def _reset_parameters(self) -> None:
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        nn.init.normal_(self.shared_u, mean=0.0, std=self.basis_init_std)
        nn.init.normal_(self.shared_v, mean=0.0, std=self.basis_init_std)

    def _basis_delta(self) -> torch.Tensor:
        return torch.einsum("or,er,ir->eoi", self.shared_u, self.expert_scales, self.shared_v)

    def forward(self, hidden: torch.Tensor, return_aux: bool = False):
        normalized = self.input_norm(hidden)
        router_logits = self.router(normalized) / self.temperature
        router_probs = torch.softmax(router_logits, dim=-1)

        dropped_hidden = self.expert_dropout(normalized)
        total_weight = self.expert_weight + self._basis_delta()
        expert_outputs = torch.einsum("bti,eoi->bteo", dropped_hidden, total_weight)
        expert_outputs = expert_outputs + self.expert_bias.view(1, 1, self.num_experts, -1)
        mixed = torch.sum(router_probs.unsqueeze(-1) * expert_outputs, dim=-2)
        output = self.base(hidden) + mixed
        if not return_aux:
            return output

        mean_router_probs = router_probs.mean(dim=(0, 1))
        load_balance_loss = torch.sum(
            mean_router_probs * torch.log(mean_router_probs * self.num_experts + 1e-8)
        )
        z_loss = torch.mean(router_logits.pow(2))
        ortho_u = self.shared_u.transpose(0, 1) @ self.shared_u
        ortho_v = self.shared_v.transpose(0, 1) @ self.shared_v
        identity = torch.eye(self.basis_rank, device=hidden.device, dtype=hidden.dtype)
        basis_ortho_loss = (ortho_u - identity).pow(2).mean() + (ortho_v - identity).pow(2).mean()
        basis_scale_loss = self.expert_scales.pow(2).mean()
        aux = {
            "router_probs_mean": mean_router_probs.detach(),
            "router_entropy": (-router_probs * torch.log(router_probs.clamp_min(1e-8))).sum(dim=-1).mean().detach(),
            "load_balance_loss": load_balance_loss,
            "z_loss": z_loss,
            "basis_ortho_loss": basis_ortho_loss,
            "basis_scale_loss": basis_scale_loss,
        }
        return output, aux


class SkillGPT(nn.Module):
    def __init__(self,
                 action_dim,
                 start_token,
                 vocab_size,
                 block_size,
                 n_layer,
                 n_head,
                 n_embd,
                 attn_pdrop,
                 embd_pdrop,
                 beam_size,  # value of k for top k sampling
                 temperature,  # temperature for sampling
                 device,
                 prediction_mode: str = "packed",
                 input_vocab_size: Optional[int] = None,
                 levels: Optional[Sequence[int]] = None,
                 head_type: str = "linear",
                 residual_hidden_dim: Optional[int] = None,
                 residual_dropout: float = 0.0,
                 num_experts: int = 4,
                 expert_dropout: float = 0.0,
                 router_temperature: float = 1.0,
                 router_load_balance_weight: float = 0.0,
                 router_z_loss_weight: float = 0.0,
                 shared_basis_rank: int = 16,
                 shared_basis_init_std: float = 0.02,
                 shared_basis_ortho_weight: float = 0.0,
                 shared_basis_scale_weight: float = 0.0,
                 shared_basis_freeze_expert_skeleton: bool = False,
                 shared_basis_freeze_base: bool = False,
                 backbone_moe_num_layers: int = 0,
                 backbone_moe_variant: str = "topk",
                 backbone_moe_num_experts: int = 4,
                 backbone_moe_top_k: int = 2,
                 backbone_moe_router_hidden_dim: Optional[int] = None,
                 backbone_soft_moe_num_slots: Optional[int] = None,
                 backbone_moe_router_conditioning: str = "none",
                 learnable_tgca: Optional[Dict[str, Any]] = None,
                 ):
        super().__init__()
        self.action_dim = action_dim
        self.start_token = int(start_token)
        self.block_size = block_size
        self.n_embd = n_embd
        self.beam_size = beam_size
        self.temperature = temperature
        self.device = device
        self.prediction_mode = prediction_mode
        self.output_vocab_size = int(vocab_size)
        self.input_vocab_size = int(self.output_vocab_size if input_vocab_size is None else input_vocab_size)
        self.head_type = str(head_type)
        self.residual_hidden_dim = int(residual_hidden_dim or n_embd)
        self.residual_dropout = float(residual_dropout)
        self.num_experts = int(num_experts)
        self.expert_dropout = float(expert_dropout)
        self.router_temperature = float(router_temperature)
        self.router_load_balance_weight = float(router_load_balance_weight)
        self.router_z_loss_weight = float(router_z_loss_weight)
        self.shared_basis_rank = int(shared_basis_rank)
        self.shared_basis_init_std = float(shared_basis_init_std)
        self.shared_basis_ortho_weight = float(shared_basis_ortho_weight)
        self.shared_basis_scale_weight = float(shared_basis_scale_weight)
        self.shared_basis_freeze_expert_skeleton = bool(shared_basis_freeze_expert_skeleton)
        self.shared_basis_freeze_base = bool(shared_basis_freeze_base)
        self.backbone_moe_num_layers = int(max(backbone_moe_num_layers, 0))
        self.backbone_moe_variant = str(backbone_moe_variant)
        self.backbone_moe_num_experts = int(backbone_moe_num_experts)
        self.backbone_moe_top_k = int(max(backbone_moe_top_k, 1))
        self.backbone_moe_router_hidden_dim = (
            None if backbone_moe_router_hidden_dim is None else int(backbone_moe_router_hidden_dim)
        )
        self.backbone_soft_moe_num_slots = (
            None if backbone_soft_moe_num_slots is None else int(backbone_soft_moe_num_slots)
        )
        self.backbone_moe_router_conditioning = str(backbone_moe_router_conditioning)
        learnable_tgca = {} if learnable_tgca is None else dict(learnable_tgca)
        self.learnable_tgca_cfg: Dict[str, Any] = {
            "enabled": bool(learnable_tgca.get("enabled", False)),
            "num_layers": int(learnable_tgca.get("num_layers", 2)),
            "hidden_dim": int(learnable_tgca.get("hidden_dim", n_embd)),
            "dropout": float(learnable_tgca.get("dropout", 0.0)),
            "early_window": int(learnable_tgca.get("early_window", 5)),
            "use_time": bool(learnable_tgca.get("use_time", True)),
            "use_state_summary": bool(learnable_tgca.get("use_state_summary", True)),
            "use_visual_summary": bool(learnable_tgca.get("use_visual_summary", True)),
            "use_task_summary": bool(learnable_tgca.get("use_task_summary", True)),
            "use_obs_summary": bool(learnable_tgca.get("use_obs_summary", False)),
        }
        self.learnable_tgca_enabled = bool(self.learnable_tgca_cfg["enabled"])
        if self.backbone_moe_router_conditioning not in {"none", "task", "task_stage"}:
            raise ValueError(
                f"Unsupported backbone_moe_router_conditioning: {self.backbone_moe_router_conditioning}"
            )
        self.backbone_moe_router_context_dim = 0
        if self.backbone_moe_router_conditioning in {"task", "task_stage"}:
            self.backbone_moe_router_context_dim += n_embd
        if self.backbone_moe_router_conditioning == "task_stage":
            self.backbone_moe_router_context_dim += 3
        self.sampling_mode = "topk"
        self.top_p = 0.9
        self._last_generation_diagnostics = None
        self._adaptive_decoding: Dict[str, Any] = {
            "enabled": False,
            "entropy_threshold": None,
            "soft_top_n": 4,
            "soft_top_p": 0.9,
            "dynamic_entropy_enabled": False,
            "dynamic_entropy_low_threshold": 0.0,
            "dynamic_entropy_high_threshold": 0.0,
            "dynamic_entropy_mid_top_n": 2,
            "dynamic_entropy_high_top_n": 4,
            "candidate_strategy": "topk",
            "levelwise_feedback_mode": "packed",
            "hybrid_alpha": 0.5,
            "anchor_scale": 0.0,
            "persistence_window": 0,
            "delayed_commitment": False,
            "boundary_only": True,
            "trigger_only": False,
        }
        self._tgca: Dict[str, Any] = {
            "enabled": False,
            "alpha": 0.25,
            "obs_mix": 0.7,
            "time_decay": 2.0,
            "early_window": 4,
            "use_time": True,
            "use_state_summary": False,
            "use_visual_summary": False,
            "use_task_token": True,
            "use_obs_summary": True,
            "state_scale": 1.0,
            "task_scale": 1.0,
            "visual_scale": 0.3,
        }
        self._last_tgca_gate_mean = None

        if self.prediction_mode not in {"packed", "level"}:
            raise ValueError(f"Unsupported prediction_mode: {self.prediction_mode}")
        if self.head_type not in {"linear", "residual_current", "router_moe", "router_moe_shared_basis"}:
            raise ValueError(f"Unsupported head_type: {self.head_type}")

        self.tok_emb = nn.Embedding(self.input_vocab_size + 1, n_embd)
        self.add_positional_emb = Summer(PositionalEncoding1D(n_embd))
        if self.backbone_moe_num_layers > 0 or self.learnable_tgca_enabled:
            moe_start_layer = max(0, n_layer - self.backbone_moe_num_layers)
            tgca_start_layer = max(0, n_layer - max(0, int(self.learnable_tgca_cfg["num_layers"])))
            decoder_layers = []
            for layer_idx in range(n_layer):
                decoder_layers.append(
                    SkillGPTTransformerBlock(
                        d_model=n_embd,
                        nhead=n_head,
                        dim_feedforward=4 * n_embd,
                        dropout=attn_pdrop,
                        activation='gelu',
                        batch_first=True,
                        norm_first=True,
                        use_moe_ffn=layer_idx >= moe_start_layer,
                        moe_variant=self.backbone_moe_variant,
                        moe_num_experts=self.backbone_moe_num_experts,
                        moe_top_k=self.backbone_moe_top_k,
                        moe_router_hidden_dim=self.backbone_moe_router_hidden_dim,
                        moe_num_slots=self.backbone_soft_moe_num_slots,
                        moe_router_context_dim=self.backbone_moe_router_context_dim,
                        use_tgca=self.learnable_tgca_enabled and layer_idx >= tgca_start_layer,
                        tgca_hidden_dim=self.learnable_tgca_cfg["hidden_dim"],
                        tgca_dropout=self.learnable_tgca_cfg["dropout"],
                    )
                )
            self.decoder = SkillGPTDecoderStack(decoder_layers)
        else:
            self.decoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=n_embd,
                    nhead=n_head,
                    dim_feedforward=4 * n_embd,
                    dropout=attn_pdrop,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True
                ),
                num_layers=n_layer,
                enable_nested_tensor=False,
            )
        self.drop = nn.Dropout(embd_pdrop)
        self.lnf = nn.LayerNorm(n_embd)
        if self.learnable_tgca_enabled:
            self.learnable_tgca_task_proj = nn.Linear(n_embd, n_embd)
            self.learnable_tgca_state_proj = nn.Linear(n_embd, n_embd)
            self.learnable_tgca_visual_proj = nn.Linear(n_embd, n_embd)
            self.learnable_tgca_obs_proj = nn.Linear(n_embd, n_embd)
            self.learnable_tgca_time_emb = nn.Embedding(self.block_size + 1, n_embd)
        else:
            self.learnable_tgca_task_proj = None
            self.learnable_tgca_state_proj = None
            self.learnable_tgca_visual_proj = None
            self.learnable_tgca_obs_proj = None
            self.learnable_tgca_time_emb = None

        self.head = None
        self.level_heads = None
        self.levels = None
        self.register_buffer("level_sizes", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("level_basis", torch.empty(0, dtype=torch.long), persistent=False)

        if self.prediction_mode == "packed":
            self.head = self._build_output_head(self.output_vocab_size)
        elif levels is not None:
            self.configure_levels(levels)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        missing_keys[:] = [
            key for key in missing_keys
            if not (
                key.startswith(prefix + "learnable_tgca_")
                or (".tgca_adapter." in key and key.startswith(prefix + "decoder.layers."))
            )
        ]

    def clear_generation_diagnostics(self) -> None:
        self._last_generation_diagnostics = None
        self._last_tgca_gate_mean = None

    def pop_last_generation_diagnostics(self):
        diagnostics = self._last_generation_diagnostics
        self._last_generation_diagnostics = None
        return diagnostics

    def configure_adaptive_decoding(
        self,
        *,
        enabled: Optional[bool] = None,
        entropy_threshold: Optional[float] = None,
        soft_top_n: Optional[int] = None,
        soft_top_p: Optional[float] = None,
        dynamic_entropy_enabled: Optional[bool] = None,
        dynamic_entropy_low_threshold: Optional[float] = None,
        dynamic_entropy_high_threshold: Optional[float] = None,
        dynamic_entropy_mid_top_n: Optional[int] = None,
        dynamic_entropy_high_top_n: Optional[int] = None,
        candidate_strategy: Optional[str] = None,
        levelwise_feedback_mode: Optional[str] = None,
        hybrid_alpha: Optional[float] = None,
        anchor_scale: Optional[float] = None,
        persistence_window: Optional[int] = None,
        delayed_commitment: Optional[bool] = None,
        boundary_only: Optional[bool] = None,
        trigger_only: Optional[bool] = None,
    ) -> None:
        if enabled is not None:
            self._adaptive_decoding["enabled"] = bool(enabled)
        if entropy_threshold is not None:
            self._adaptive_decoding["entropy_threshold"] = float(entropy_threshold)
        if soft_top_n is not None:
            self._adaptive_decoding["soft_top_n"] = int(soft_top_n)
        if soft_top_p is not None:
            self._adaptive_decoding["soft_top_p"] = float(soft_top_p)
        if dynamic_entropy_enabled is not None:
            self._adaptive_decoding["dynamic_entropy_enabled"] = bool(dynamic_entropy_enabled)
        if dynamic_entropy_low_threshold is not None:
            self._adaptive_decoding["dynamic_entropy_low_threshold"] = float(dynamic_entropy_low_threshold)
        if dynamic_entropy_high_threshold is not None:
            self._adaptive_decoding["dynamic_entropy_high_threshold"] = float(dynamic_entropy_high_threshold)
        if dynamic_entropy_mid_top_n is not None:
            self._adaptive_decoding["dynamic_entropy_mid_top_n"] = int(dynamic_entropy_mid_top_n)
        if dynamic_entropy_high_top_n is not None:
            self._adaptive_decoding["dynamic_entropy_high_top_n"] = int(dynamic_entropy_high_top_n)
        if candidate_strategy is not None:
            self._adaptive_decoding["candidate_strategy"] = str(candidate_strategy)
        if levelwise_feedback_mode is not None:
            self._adaptive_decoding["levelwise_feedback_mode"] = str(levelwise_feedback_mode)
        if hybrid_alpha is not None:
            self._adaptive_decoding["hybrid_alpha"] = float(hybrid_alpha)
        if anchor_scale is not None:
            self._adaptive_decoding["anchor_scale"] = float(anchor_scale)
        if persistence_window is not None:
            self._adaptive_decoding["persistence_window"] = int(persistence_window)
        if delayed_commitment is not None:
            self._adaptive_decoding["delayed_commitment"] = bool(delayed_commitment)
        if boundary_only is not None:
            self._adaptive_decoding["boundary_only"] = bool(boundary_only)
        if trigger_only is not None:
            self._adaptive_decoding["trigger_only"] = bool(trigger_only)

    def disable_adaptive_decoding(self) -> None:
        self._adaptive_decoding["enabled"] = False

    def configure_sampling(self, sampling_mode: Optional[str] = None, top_p: Optional[float] = None) -> None:
        if sampling_mode is not None:
            self.sampling_mode = str(sampling_mode)
        if top_p is not None:
            self.top_p = float(top_p)

    def configure_tgca(
        self,
        *,
        enabled: Optional[bool] = None,
        alpha: Optional[float] = None,
        obs_mix: Optional[float] = None,
        time_decay: Optional[float] = None,
        early_window: Optional[int] = None,
        use_time: Optional[bool] = None,
        use_state_summary: Optional[bool] = None,
        use_visual_summary: Optional[bool] = None,
        use_task_token: Optional[bool] = None,
        use_obs_summary: Optional[bool] = None,
        state_scale: Optional[float] = None,
        task_scale: Optional[float] = None,
        visual_scale: Optional[float] = None,
    ) -> None:
        if enabled is not None:
            self._tgca["enabled"] = bool(enabled)
        if alpha is not None:
            self._tgca["alpha"] = float(alpha)
        if obs_mix is not None:
            self._tgca["obs_mix"] = float(obs_mix)
        if time_decay is not None:
            self._tgca["time_decay"] = float(time_decay)
        if early_window is not None:
            self._tgca["early_window"] = int(early_window)
        if use_time is not None:
            self._tgca["use_time"] = bool(use_time)
        if use_state_summary is not None:
            self._tgca["use_state_summary"] = bool(use_state_summary)
        if use_visual_summary is not None:
            self._tgca["use_visual_summary"] = bool(use_visual_summary)
        if use_task_token is not None:
            self._tgca["use_task_token"] = bool(use_task_token)
        if use_obs_summary is not None:
            self._tgca["use_obs_summary"] = bool(use_obs_summary)
        if state_scale is not None:
            self._tgca["state_scale"] = float(state_scale)
        if task_scale is not None:
            self._tgca["task_scale"] = float(task_scale)
        if visual_scale is not None:
            self._tgca["visual_scale"] = float(visual_scale)

    def disable_tgca(self) -> None:
        self._tgca["enabled"] = False

    def _build_output_head(self, output_dim: int):
        if self.head_type == "linear":
            return nn.Linear(self.n_embd, int(output_dim))
        if self.head_type == "residual_current":
            return ResidualCurrentHead(
                input_dim=self.n_embd,
                output_dim=int(output_dim),
                residual_hidden_dim=self.residual_hidden_dim,
                residual_dropout=self.residual_dropout,
            )
        if self.head_type == "router_moe_shared_basis":
            return SharedBasisRouterMoEHead(
                input_dim=self.n_embd,
                output_dim=int(output_dim),
                num_experts=self.num_experts,
                expert_dropout=self.expert_dropout,
                temperature=self.router_temperature,
                basis_rank=self.shared_basis_rank,
                basis_init_std=self.shared_basis_init_std,
                freeze_expert_skeleton=self.shared_basis_freeze_expert_skeleton,
                freeze_base=self.shared_basis_freeze_base,
            )
        return RouterMoEHead(
            input_dim=self.n_embd,
            output_dim=int(output_dim),
            num_experts=self.num_experts,
            expert_dropout=self.expert_dropout,
            temperature=self.router_temperature,
        )

    @staticmethod
    def aggregate_auxiliary_dicts(aux_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(aux_list) == 0:
            return {}
        aggregated: Dict[str, Any] = {}
        all_keys = sorted({key for aux in aux_list for key in aux.keys()})
        for key in all_keys:
            values = [aux[key] for aux in aux_list if key in aux]
            if len(values) == 0:
                continue
            if key in {"load_balance_loss", "z_loss", "basis_ortho_loss", "basis_scale_loss"}:
                aggregated[key] = sum(values)
                continue
            if torch.is_tensor(values[0]):
                aggregated[key] = torch.stack(values, dim=0).mean(dim=0)
            else:
                aggregated[key] = sum(values) / len(values)
        return aggregated

    _aggregate_aux_list = aggregate_auxiliary_dicts

    def configure_levels(self, levels: Sequence[int]) -> None:
        if self.prediction_mode != "level":
            return

        parsed_levels = [int(v) for v in levels]
        if len(parsed_levels) == 0:
            raise ValueError("`levels` must be non-empty for level-wise prediction.")

        basis = [1]
        for level in parsed_levels[:-1]:
            basis.append(basis[-1] * int(level))

        self.levels = parsed_levels
        self.level_sizes = torch.tensor(parsed_levels, dtype=torch.long)
        self.level_basis = torch.tensor(basis, dtype=torch.long)
        self.level_heads = nn.ModuleList(
            [self._build_output_head(int(level)) for level in parsed_levels]
        )

    @property
    def is_levelwise(self) -> bool:
        return self.prediction_mode == "level"

    @staticmethod
    def _decoder_supports_is_causal(decoder):
        return "is_causal" in inspect.signature(decoder.forward).parameters

    def _ensure_levelwise_ready(self) -> None:
        if (not self.is_levelwise) or (self.level_heads is None) or (self.levels is None):
            raise RuntimeError("Level-wise SkillGPT heads are not configured yet.")

    def output_from_hidden(self, hidden: torch.Tensor, context: torch.Tensor, return_aux: bool = False):
        if not self.is_levelwise:
            if self.head_type in {"router_moe", "router_moe_shared_basis"}:
                if return_aux:
                    logits, aux = self.head(hidden, return_aux=True)
                    return logits, aux
                return self.head(hidden, return_aux=False)
            if return_aux:
                return self.head(hidden), {}
            return self.head(hidden)

        self._ensure_levelwise_ready()
        logits = []
        aux_list = []
        for head in self.level_heads:
            if self.head_type in {"router_moe", "router_moe_shared_basis"}:
                if return_aux:
                    dim_logits, dim_aux = head(hidden, return_aux=True)
                    logits.append(dim_logits)
                    aux_list.append(dim_aux)
                else:
                    logits.append(head(hidden, return_aux=False))
            else:
                logits.append(head(hidden))
        if return_aux:
            return logits, self.aggregate_auxiliary_dicts(aux_list)
        return logits

    def output_head_parameter_groups(self):
        if not self.is_levelwise:
            return {"head": list(self.head.parameters())}

        groups = {}
        self._ensure_levelwise_ready()
        for level_idx, head in enumerate(self.level_heads):
            head_groups = {"head": list(head.parameters())}
            for name, params in head_groups.items():
                groups.setdefault(name, [])
                groups[name].extend(params)
        return groups

    def _run_decoder(self, x: torch.Tensor, mask: torch.Tensor, return_aux: bool = False):
        router_context = None
        if isinstance(self.decoder, SkillGPTDecoderStack):
            raise RuntimeError("_run_decoder requires explicit router_context for SkillGPTDecoderStack.")
        if self._decoder_supports_is_causal(self.decoder):
            decoded = self.decoder(x, mask=mask, is_causal=True)
        else:
            decoded = self.decoder(x, mask=mask)
        if return_aux:
            return decoded, {}
        return decoded

    def _run_decoder_with_router_context(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        router_context: Optional[torch.Tensor],
        tgca_context: Optional[torch.Tensor] = None,
        tgca_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        if isinstance(self.decoder, SkillGPTDecoderStack):
            return self.decoder(
                x,
                mask=mask,
                is_causal=True,
                return_aux=return_aux,
                router_context=router_context,
                tgca_context=tgca_context,
                tgca_mask=tgca_mask,
            )
        if self._decoder_supports_is_causal(self.decoder):
            decoded = self.decoder(x, mask=mask, is_causal=True)
        else:
            decoded = self.decoder(x, mask=mask)
        if return_aux:
            return decoded, {}
        return decoded

    def _build_backbone_router_context(
        self,
        token_embeddings: torch.Tensor,
        context: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if self.backbone_moe_router_context_dim <= 0:
            return None

        batch_size = token_embeddings.shape[0]
        token_len = token_embeddings.shape[1]
        context_len = context.shape[1]
        total_len = context_len + token_len
        features = []

        if self.backbone_moe_router_conditioning in {"task", "task_stage"}:
            task_token = context[:, :1, :]
            features.append(task_token.expand(batch_size, total_len, -1))

        if self.backbone_moe_router_conditioning == "task_stage":
            stage = torch.zeros(batch_size, total_len, 3, device=context.device, dtype=context.dtype)
            if token_len > 0:
                stage_ids = torch.ones(token_len, device=context.device, dtype=torch.long)
                stage_ids[0] = 0
                if token_len > 1:
                    stage_ids[-1] = 2
                stage_onehot = F.one_hot(stage_ids, num_classes=3).to(dtype=context.dtype)
                stage[:, context_len:, :] = stage_onehot.unsqueeze(0).expand(batch_size, -1, -1)
            features.append(stage)

        if len(features) == 0:
            return None
        return torch.cat(features, dim=-1)

    def _build_learnable_tgca_context(
        self,
        token_embeddings: torch.Tensor,
        context: torch.Tensor,
        tgca_condition: Optional[Dict[str, torch.Tensor]],
    ):
        if not self.learnable_tgca_enabled:
            return None, None

        batch_size = token_embeddings.shape[0]
        token_len = token_embeddings.shape[1]
        context_len = context.shape[1]
        device = token_embeddings.device
        dtype = token_embeddings.dtype

        total_len = context_len + token_len
        if token_len == 0:
            return (
                torch.zeros(batch_size, total_len, self.n_embd, device=device, dtype=dtype),
                torch.zeros(batch_size, total_len, device=device, dtype=dtype),
            )

        tgca_condition = tgca_condition or {}
        def _summary_tensor(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if tensor is None:
                return None
            if tensor.dim() == 3:
                return tensor.mean(dim=1)
            if tensor.dim() == 2:
                return tensor
            raise ValueError(f"Unsupported TGCA summary tensor shape: {tuple(tensor.shape)}")

        token_context_terms = []
        if self.learnable_tgca_cfg["use_task_summary"]:
            task_summary = _summary_tensor(tgca_condition.get("task_summary", context[:, :1, :].squeeze(1)))
            token_context_terms.append(
                self.learnable_tgca_task_proj(task_summary).unsqueeze(1).expand(-1, token_len, -1)
            )
        if self.learnable_tgca_cfg["use_state_summary"]:
            state_summary = _summary_tensor(tgca_condition.get("state_summary", None))
            if state_summary is not None:
                token_context_terms.append(
                    self.learnable_tgca_state_proj(state_summary).unsqueeze(1).expand(-1, token_len, -1)
                )
        if self.learnable_tgca_cfg["use_visual_summary"]:
            visual_summary = _summary_tensor(tgca_condition.get("visual_summary", None))
            if visual_summary is not None:
                token_context_terms.append(
                    self.learnable_tgca_visual_proj(visual_summary).unsqueeze(1).expand(-1, token_len, -1)
                )
        if self.learnable_tgca_cfg["use_obs_summary"] and context_len > 1:
            obs_summary = context[:, 1:, :].mean(dim=1)
            token_context_terms.append(
                self.learnable_tgca_obs_proj(obs_summary).unsqueeze(1).expand(-1, token_len, -1)
            )
        if self.learnable_tgca_cfg["use_time"]:
            positions = torch.arange(token_len, device=device, dtype=torch.long).clamp(max=self.block_size)
            token_context_terms.append(
                self.learnable_tgca_time_emb(positions).unsqueeze(0).expand(batch_size, -1, -1)
            )

        if len(token_context_terms) == 0:
            token_context = torch.zeros(batch_size, token_len, self.n_embd, device=device, dtype=dtype)
        else:
            token_context = torch.stack(token_context_terms, dim=0).sum(dim=0)

        full_context = torch.zeros(batch_size, total_len, self.n_embd, device=device, dtype=dtype)
        full_context[:, context_len:, :] = token_context

        early_window = int(self.learnable_tgca_cfg["early_window"])
        token_mask = torch.ones(1, token_len, device=device, dtype=dtype)
        if early_window > 0:
            token_mask = (torch.arange(token_len, device=device).unsqueeze(0) < early_window).to(dtype=dtype)
        full_mask = torch.zeros(batch_size, total_len, device=device, dtype=dtype)
        full_mask[:, context_len:] = token_mask.expand(batch_size, -1)
        return full_context, full_mask

    def _apply_tgca(
        self,
        token_hidden: torch.Tensor,
        context: torch.Tensor,
        tgca_condition: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        cfg = self._tgca
        self._last_tgca_gate_mean = None
        if (not bool(cfg.get("enabled", False))) or token_hidden.numel() == 0:
            return token_hidden

        hidden_norm = F.layer_norm(token_hidden, (token_hidden.shape[-1],))
        cond_terms = []
        cond_weights = []

        def _append_term(enabled: bool, tensor: Optional[torch.Tensor], weight: float):
            if (not enabled) or (tensor is None):
                return
            if tensor.dim() == 2:
                tensor_expanded = tensor.unsqueeze(1)
            else:
                tensor_expanded = tensor
            cond_terms.append(F.layer_norm(tensor_expanded, (tensor_expanded.shape[-1],)))
            cond_weights.append(max(float(weight), 0.0))

        tgca_condition = tgca_condition or {}
        task_token = tgca_condition.get("task_summary", context[:, :1, :])
        visual_summary = tgca_condition.get("visual_summary", None)
        state_summary = tgca_condition.get("state_summary", None)
        if bool(cfg.get("use_obs_summary", True)):
            if context.shape[1] > 1:
                obs_summary = context[:, 1:, :].mean(dim=1, keepdim=True)
            else:
                obs_summary = context[:, :1, :]
        else:
            obs_summary = None

        _append_term(bool(cfg.get("use_task_token", True)), task_token, float(cfg.get("task_scale", 1.0)))
        _append_term(bool(cfg.get("use_state_summary", False)), state_summary, float(cfg.get("state_scale", 1.0)))
        _append_term(bool(cfg.get("use_visual_summary", False)), visual_summary, float(cfg.get("visual_scale", 0.3)))
        _append_term(bool(cfg.get("use_obs_summary", True)), obs_summary, float(cfg.get("obs_mix", 0.7)))

        if len(cond_terms) == 0:
            cond = hidden_norm
        else:
            weight_sum = max(sum(cond_weights), 1e-6)
            cond = sum(term * (weight / weight_sum) for term, weight in zip(cond_terms, cond_weights))
            cond = cond.expand(-1, token_hidden.shape[1], -1)

        gate_logits = hidden_norm * cond

        if bool(cfg.get("use_time", True)):
            token_len = token_hidden.shape[1]
            positions = torch.arange(token_len, device=token_hidden.device, dtype=token_hidden.dtype)
            positions = positions / max(token_len - 1, 1)
            time_bias = torch.exp(-float(cfg.get("time_decay", 2.0)) * positions).view(1, token_len, 1)
            gate_logits = gate_logits + time_bias

        early_window = max(0, int(cfg.get("early_window", 4)))
        if early_window > 0:
            early_mask = (
                torch.arange(token_hidden.shape[1], device=token_hidden.device).view(1, -1, 1) < early_window
            ).to(dtype=token_hidden.dtype)
        else:
            early_mask = torch.ones(
                (1, token_hidden.shape[1], 1),
                device=token_hidden.device,
                dtype=token_hidden.dtype,
            )

        gate = torch.sigmoid(gate_logits) * early_mask
        alpha = float(cfg.get("alpha", 0.25))
        updated_hidden = token_hidden + alpha * gate * cond
        self._last_tgca_gate_mean = gate.mean(dim=-1).detach().cpu()
        return updated_hidden

    def encode_hidden(self, idx, context, tgca_condition: Optional[Dict[str, torch.Tensor]] = None, return_aux: bool = False):
        x = self.tok_emb(idx)
        x = self.add_positional_emb(x)
        router_context = self._build_backbone_router_context(x, context)
        learnable_tgca_context, learnable_tgca_mask = self._build_learnable_tgca_context(x, context, tgca_condition)
        x = torch.cat([context, x], dim=1)
        x = self.drop(x)
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
        decoder_return_aux = return_aux or self.learnable_tgca_enabled
        if decoder_return_aux:
            x, aux = self._run_decoder_with_router_context(
                x,
                mask,
                router_context,
                tgca_context=learnable_tgca_context,
                tgca_mask=learnable_tgca_mask,
                return_aux=True,
            )
        else:
            x = self._run_decoder_with_router_context(
                x,
                mask,
                router_context,
                tgca_context=learnable_tgca_context,
                tgca_mask=learnable_tgca_mask,
                return_aux=False,
            )
        x = x[:, context.size(1):, :]
        x = self.lnf(x)
        x = self._apply_tgca(x, context, tgca_condition=tgca_condition)
        if decoder_return_aux and "tgca_gate_mean" in aux:
            gate_mean = aux["tgca_gate_mean"]
            if torch.is_tensor(gate_mean):
                self._last_tgca_gate_mean = torch.full(
                    (x.shape[0], x.shape[1]),
                    float(gate_mean.item()),
                    device="cpu",
                )
        if return_aux:
            return x, aux
        return x

    def encode_hidden_from_token_embeddings(
        self,
        token_embeddings: torch.Tensor,
        context,
        tgca_condition: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
    ):
        x = self.add_positional_emb(token_embeddings)
        router_context = self._build_backbone_router_context(x, context)
        learnable_tgca_context, learnable_tgca_mask = self._build_learnable_tgca_context(
            token_embeddings,
            context,
            tgca_condition,
        )
        x = torch.cat([context, x], dim=1)
        x = self.drop(x)
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
        decoder_return_aux = return_aux or self.learnable_tgca_enabled
        if decoder_return_aux:
            x, aux = self._run_decoder_with_router_context(
                x,
                mask,
                router_context,
                tgca_context=learnable_tgca_context,
                tgca_mask=learnable_tgca_mask,
                return_aux=True,
            )
        else:
            x = self._run_decoder_with_router_context(
                x,
                mask,
                router_context,
                tgca_context=learnable_tgca_context,
                tgca_mask=learnable_tgca_mask,
                return_aux=False,
            )
        x = x[:, context.size(1):, :]
        x = self.lnf(x)
        x = self._apply_tgca(x, context, tgca_condition=tgca_condition)
        if decoder_return_aux and "tgca_gate_mean" in aux:
            gate_mean = aux["tgca_gate_mean"]
            if torch.is_tensor(gate_mean):
                self._last_tgca_gate_mean = torch.full(
                    (x.shape[0], x.shape[1]),
                    float(gate_mean.item()),
                    device="cpu",
                )
        if return_aux:
            return x, aux
        return x

    def forward(self, idx, context, tgca_condition: Optional[Dict[str, torch.Tensor]] = None) -> TensorOrList:
        x = self.encode_hidden(idx, context, tgca_condition=tgca_condition)
        return self.output_from_hidden(x, context)

    def forward_with_token_embeddings(
        self,
        token_embeddings: torch.Tensor,
        context,
        tgca_condition: Optional[Dict[str, torch.Tensor]] = None,
    ) -> TensorOrList:
        x = self.encode_hidden_from_token_embeddings(token_embeddings, context, tgca_condition=tgca_condition)
        return self.output_from_hidden(x, context)

    def level_indices_to_packed_indices(self, level_indices: torch.Tensor) -> torch.Tensor:
        self._ensure_levelwise_ready()
        basis = self.level_basis.to(device=level_indices.device)
        return (level_indices.long() * basis).sum(dim=-1).long()

    def packed_indices_to_level_indices(self, packed_indices: torch.Tensor) -> torch.Tensor:
        self._ensure_levelwise_ready()
        basis = self.level_basis.to(device=packed_indices.device)
        levels = self.level_sizes.to(device=packed_indices.device)
        return (packed_indices.unsqueeze(-1) // basis) % levels

    def greedy_indices_from_logits(self, logits: TensorOrList) -> torch.Tensor:
        if not self.is_levelwise:
            return torch.argmax(logits, dim=-1)
        level_indices = torch.stack([torch.argmax(dim_logits, dim=-1) for dim_logits in logits], dim=-1)
        return self.level_indices_to_packed_indices(level_indices)

    def sample_indices_from_logits(self, logits: TensorOrList) -> torch.Tensor:
        if not self.is_levelwise:
            probs = torch.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, probs.size(-1)), num_samples=1)
            return sampled.view(logits.shape[0], logits.shape[1])

        sampled_levels = []
        for dim_logits in logits:
            probs = torch.softmax(dim_logits, dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, probs.size(-1)), num_samples=1)
            sampled_levels.append(sampled.view(dim_logits.shape[0], dim_logits.shape[1]))
        level_indices = torch.stack(sampled_levels, dim=-1)
        return self.level_indices_to_packed_indices(level_indices)

    def _next_indices_from_level_logits(self, logits: List[torch.Tensor], greedy: bool) -> torch.Tensor:
        self._ensure_levelwise_ready()
        next_levels = []
        for dim_logits in logits:
            last_logits = dim_logits[:, -1, :]
            if greedy:
                next_level = torch.argmax(last_logits, dim=-1, keepdim=True)
            else:
                top_k = min(self.beam_size, last_logits.shape[-1])
                next_level = top_k_sampling(last_logits, top_k, self.temperature)
            next_levels.append(next_level)
        next_levels = torch.cat(next_levels, dim=-1)
        return self.level_indices_to_packed_indices(next_levels).unsqueeze(-1)

    @staticmethod
    def _truncate_probs_topk(probs: torch.Tensor, top_n: int) -> torch.Tensor:
        top_n = max(1, min(int(top_n), probs.shape[-1]))
        top_values, top_indices = torch.topk(probs, k=top_n, dim=-1)
        truncated = torch.zeros_like(probs)
        truncated.scatter_(dim=-1, index=top_indices, src=top_values)
        return truncated / truncated.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _soft_token_embedding_from_probs(
        self,
        probs: torch.Tensor,
        top_n: int,
        candidate_strategy: str = "topk",
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        if candidate_strategy == "topp":
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_remove = cumulative_probs > float(top_p if top_p is not None else self.top_p)
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False
            sorted_keep = ~sorted_remove
            filtered_sorted_probs = sorted_probs * sorted_keep
            filtered_probs = torch.zeros_like(probs)
            filtered_probs.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_probs)
            filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            filtered_probs = self._truncate_probs_topk(probs, top_n=top_n)
        vocab_embeddings = self.tok_emb.weight[: self.output_vocab_size]
        return filtered_probs @ vocab_embeddings

    def _last_level_logits_to_packed_probs(self, logits: List[torch.Tensor]) -> torch.Tensor:
        self._ensure_levelwise_ready()
        level_probs = [torch.softmax(dim_logits[:, -1, :], dim=-1) for dim_logits in logits]
        packed_vocab = torch.arange(self.output_vocab_size, device=level_probs[0].device, dtype=torch.long)
        packed_levels = self.packed_indices_to_level_indices(packed_vocab)

        batch_size = level_probs[0].shape[0]
        packed_probs = torch.ones(
            (batch_size, self.output_vocab_size),
            device=level_probs[0].device,
            dtype=level_probs[0].dtype,
        )
        for dim, dim_probs in enumerate(level_probs):
            gather_idx = packed_levels[:, dim].view(1, -1).expand(batch_size, -1)
            packed_probs = packed_probs * dim_probs.gather(-1, gather_idx)
        return packed_probs / packed_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _level_embedding_tables(self, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
        self._ensure_levelwise_ready()
        packed_vocab = torch.arange(self.output_vocab_size, device=device, dtype=torch.long)
        packed_levels = self.packed_indices_to_level_indices(packed_vocab)
        token_embeddings = self.tok_emb.weight[: self.output_vocab_size].to(device=device, dtype=dtype)
        tables = []
        for dim, level_size in enumerate(self.levels):
            dim_tables = []
            dim_assignments = packed_levels[:, dim]
            for level_idx in range(int(level_size)):
                mask = dim_assignments == level_idx
                if mask.any():
                    dim_tables.append(token_embeddings[mask].mean(dim=0))
                else:
                    dim_tables.append(token_embeddings.mean(dim=0))
            tables.append(torch.stack(dim_tables, dim=0))
        return tables

    def _factorized_level_soft_embedding(
        self,
        logits: List[torch.Tensor],
        top_n: int,
        candidate_strategy: str = "topk",
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        self._ensure_levelwise_ready()
        level_tables = self._level_embedding_tables(device=logits[0].device, dtype=logits[0].dtype)
        dim_embeddings = []
        for dim, dim_logits in enumerate(logits):
            last_logits = dim_logits[:, -1, :]
            if candidate_strategy == "topp":
                dim_probs = top_p_probs(last_logits, p=top_p if top_p is not None else self.top_p, temperature=self.temperature)
            else:
                dim_probs = torch.softmax(last_logits / max(float(self.temperature), 1e-6), dim=-1)
                dim_probs = self._truncate_probs_topk(dim_probs, top_n=top_n)
            dim_embeddings.append(dim_probs @ level_tables[dim])
        return torch.stack(dim_embeddings, dim=0).mean(dim=0)

    def _dynamic_entropy_policy(self, entropy: torch.Tensor):
        cfg = self._adaptive_decoding
        if not bool(cfg.get("dynamic_entropy_enabled", False)):
            return None, None
        low = float(cfg.get("dynamic_entropy_low_threshold", 0.0))
        high = float(cfg.get("dynamic_entropy_high_threshold", low))
        mid_top_n = max(2, int(cfg.get("dynamic_entropy_mid_top_n", cfg.get("soft_top_n", 2))))
        high_top_n = max(mid_top_n, int(cfg.get("dynamic_entropy_high_top_n", max(mid_top_n, 4))))
        soft_mask = entropy >= low
        top_n = torch.full_like(entropy, fill_value=mid_top_n, dtype=torch.long)
        top_n = torch.where(entropy >= high, torch.full_like(top_n, high_top_n), top_n)
        return soft_mask, top_n

    def _soft_token_embedding_dynamic(
        self,
        last_logits: torch.Tensor,
        top_n_per_sample: torch.Tensor,
        candidate_strategy: str = "topk",
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        result = torch.zeros(last_logits.shape[0], self.n_embd, device=last_logits.device, dtype=last_logits.dtype)
        unique_top_n = torch.unique(top_n_per_sample.detach().long())
        for top_n in unique_top_n.tolist():
            mask = top_n_per_sample == int(top_n)
            if mask.any():
                result[mask] = self._soft_token_embedding(
                    last_logits[mask],
                    top_n=max(2, int(top_n)),
                    candidate_strategy=candidate_strategy,
                    top_p=top_p,
                )
        return result

    def _levelwise_soft_feedback_embedding(
        self,
        logits: List[torch.Tensor],
        dynamic_top_n: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self._adaptive_decoding
        top_n = max(2, int(cfg.get("soft_top_n", 4)))
        candidate_strategy = str(cfg.get("candidate_strategy", "topk"))
        top_p = float(cfg.get("soft_top_p", self.top_p))
        mode = str(cfg.get("levelwise_feedback_mode", "packed"))

        if mode == "packed":
            packed_probs = self._last_level_logits_to_packed_probs(logits)
            if dynamic_top_n is not None:
                packed_logits = torch.log(packed_probs.clamp_min(1e-12))
                return self._soft_token_embedding_dynamic(
                    packed_logits,
                    top_n_per_sample=dynamic_top_n.to(device=packed_logits.device, dtype=torch.long),
                    candidate_strategy=candidate_strategy,
                    top_p=top_p,
                )
            return self._soft_token_embedding_from_probs(
                packed_probs,
                top_n=top_n,
                candidate_strategy=candidate_strategy,
                top_p=top_p,
            )
        if mode == "factorized":
            return self._factorized_level_soft_embedding(
                logits,
                top_n=max(2, int(dynamic_top_n.max().item())) if dynamic_top_n is not None else top_n,
                candidate_strategy=candidate_strategy,
                top_p=top_p,
            )
        if mode == "hybrid":
            packed_probs = self._last_level_logits_to_packed_probs(logits)
            if dynamic_top_n is not None:
                packed_emb = self._soft_token_embedding_dynamic(
                    torch.log(packed_probs.clamp_min(1e-12)),
                    top_n_per_sample=dynamic_top_n.to(device=packed_probs.device, dtype=torch.long),
                    candidate_strategy=candidate_strategy,
                    top_p=top_p,
                )
            else:
                packed_emb = self._soft_token_embedding_from_probs(
                    packed_probs,
                    top_n=top_n,
                    candidate_strategy=candidate_strategy,
                    top_p=top_p,
                )
            factorized_emb = self._factorized_level_soft_embedding(
                logits,
                top_n=max(2, int(dynamic_top_n.max().item())) if dynamic_top_n is not None else top_n,
                candidate_strategy=candidate_strategy,
                top_p=top_p,
            )
            alpha = min(max(float(cfg.get("hybrid_alpha", 0.5)), 0.0), 1.0)
            return alpha * packed_emb + (1.0 - alpha) * factorized_emb
        raise ValueError(f"Unsupported levelwise_feedback_mode: {mode}")

    def _packed_last_step_stats(self, last_logits: torch.Tensor):
        probs = torch.softmax(last_logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
        topk = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1)
        top1_prob = topk.values[:, 0]
        if topk.values.shape[-1] > 1:
            top1_margin = topk.values[:, 0] - topk.values[:, 1]
        else:
            top1_margin = top1_prob
        return entropy, top1_prob, top1_margin

    def _levelwise_last_step_stats(self, logits: List[torch.Tensor]):
        entropies, top1_probs, top1_margins = [], [], []
        for dim_logits in logits:
            entropy, top1_prob, top1_margin = self._packed_last_step_stats(dim_logits[:, -1, :])
            entropies.append(entropy)
            top1_probs.append(top1_prob)
            top1_margins.append(top1_margin)
        return (
            torch.stack(entropies, dim=-1).mean(dim=-1),
            torch.stack(top1_probs, dim=-1).mean(dim=-1),
            torch.stack(top1_margins, dim=-1).mean(dim=-1),
        )

    def _sample_from_last_logits(self, last_logits: torch.Tensor, sampling_mode: str, force_greedy_mask: Optional[torch.Tensor] = None):
        greedy_indices = torch.argmax(last_logits, dim=-1, keepdim=True)
        if sampling_mode == "greedy":
            return greedy_indices
        if sampling_mode == "topp":
            sampled_indices = top_p_sampling(last_logits, self.top_p, self.temperature)
        else:
            sampled_indices = top_k_sampling(last_logits, self.beam_size, self.temperature)
        if force_greedy_mask is None:
            return sampled_indices
        return torch.where(force_greedy_mask.view(-1, 1), greedy_indices, sampled_indices)

    def _soft_token_embedding(self, last_logits: torch.Tensor, top_n: int, candidate_strategy: str = "topk", top_p: Optional[float] = None) -> torch.Tensor:
        if candidate_strategy == "topp":
            masked_probs = top_p_probs(last_logits, top_p if top_p is not None else self.top_p, self.temperature)
            vocab_embeddings = self.tok_emb.weight[: self.output_vocab_size]
            return masked_probs @ vocab_embeddings

        scaled_logits = last_logits / max(float(self.temperature), 1e-6)
        top_n = min(int(top_n), scaled_logits.shape[-1])
        top_values, top_indices = torch.topk(scaled_logits, k=top_n, dim=-1)
        top_probs = torch.softmax(top_values, dim=-1)
        top_embeddings = self.tok_emb(top_indices)
        return torch.sum(top_probs.unsqueeze(-1) * top_embeddings, dim=1)

    def _context_anchor(self, context: torch.Tensor) -> torch.Tensor:
        if context.shape[1] <= 1:
            return context[:, 0, :]
        return context[:, 1:, :].mean(dim=1)

    def _generate_standard_indices(self, context, sampling_mode: str, tgca_condition: Optional[Dict[str, torch.Tensor]] = None):
        x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
        step_entropies = []
        step_top1_probs = []
        step_top1_margins = []
        step_tgca_gate_mean = []
        sampled_indices = []
        for _ in range(self.block_size):
            logits = self.forward(x, context, tgca_condition=tgca_condition)
            if self.is_levelwise:
                entropy, top1_prob, top1_margin = self._levelwise_last_step_stats(logits)
                next_indices = self._next_indices_from_level_logits(logits, greedy=(sampling_mode == "greedy"))
            else:
                last_logits = logits[:, -1, :self.output_vocab_size]
                entropy, top1_prob, top1_margin = self._packed_last_step_stats(last_logits)
                next_indices = self._sample_from_last_logits(last_logits, sampling_mode=sampling_mode)
            step_entropies.append(entropy.detach().cpu())
            step_top1_probs.append(top1_prob.detach().cpu())
            step_top1_margins.append(top1_margin.detach().cpu())
            if self._last_tgca_gate_mean is not None:
                step_tgca_gate_mean.append(self._last_tgca_gate_mean[:, -1].clone())
            else:
                step_tgca_gate_mean.append(torch.zeros_like(entropy.detach().cpu()))
            sampled_indices.append(next_indices.squeeze(-1).detach().cpu())
            x = torch.cat([x, next_indices], dim=1)

        self._last_generation_diagnostics = {
            "entropy": torch.stack(step_entropies, dim=1),
            "top1_prob": torch.stack(step_top1_probs, dim=1),
            "top1_margin": torch.stack(step_top1_margins, dim=1),
            "tgca_gate_mean": torch.stack(step_tgca_gate_mean, dim=1),
            "sampled_indices": torch.stack(sampled_indices, dim=1),
        }
        return x[:, 1:]

    def _generate_adaptive_packed_indices(self, context, sampling_mode: str, tgca_condition: Optional[Dict[str, torch.Tensor]] = None):
        cfg = self._adaptive_decoding
        threshold = cfg.get("entropy_threshold", None)
        use_dynamic_entropy = bool(cfg.get("dynamic_entropy_enabled", False))
        if threshold is None and (not use_dynamic_entropy):
            return self._generate_standard_indices(context, sampling_mode=sampling_mode)

        batch_size = context.shape[0]
        token_embeddings = self.tok_emb(
            torch.ones((batch_size, 1), device=self.device, dtype=torch.long) * self.start_token
        )
        sampled_indices = []
        step_entropies = []
        step_top1_probs = []
        step_top1_margins = []
        step_tgca_gate_mean = []
        step_soft_feedback = []
        step_soft_entry = []
        step_anchor_injected = []
        step_forced_commit = []
        step_dynamic_top_n = []

        hold_remaining = torch.zeros(batch_size, device=self.device, dtype=torch.long)
        force_commit_next = torch.zeros(batch_size, device=self.device, dtype=torch.bool)
        anchor = self._context_anchor(context)

        for step_idx in range(self.block_size):
            logits = self.forward_with_token_embeddings(token_embeddings, context, tgca_condition=tgca_condition)
            last_logits = logits[:, -1, :self.output_vocab_size]
            entropy, top1_prob, top1_margin = self._packed_last_step_stats(last_logits)

            current_soft = hold_remaining > 0
            boundary_gate = (step_idx == 0) if cfg.get("boundary_only", True) else True
            trigger = torch.zeros_like(current_soft)
            dynamic_top_n = None
            if boundary_gate:
                if use_dynamic_entropy:
                    dynamic_trigger, dynamic_top_n = self._dynamic_entropy_policy(entropy)
                    trigger = dynamic_trigger
                elif threshold is not None:
                    trigger = entropy >= float(threshold)
            enter_soft = trigger & (~current_soft)
            use_soft_feedback = current_soft | enter_soft

            next_indices = self._sample_from_last_logits(
                last_logits,
                sampling_mode=sampling_mode,
                force_greedy_mask=force_commit_next if cfg.get("delayed_commitment", False) else None,
            )
            discrete_embedding = self.tok_emb(next_indices).squeeze(1)
            next_embedding = discrete_embedding

            if cfg.get("trigger_only", False):
                use_soft_feedback = torch.zeros_like(use_soft_feedback)

            if use_soft_feedback.any():
                if dynamic_top_n is not None:
                    soft_embedding = self._soft_token_embedding_dynamic(
                        last_logits,
                        top_n_per_sample=dynamic_top_n.to(device=last_logits.device, dtype=torch.long),
                        candidate_strategy=str(cfg.get("candidate_strategy", "topk")),
                        top_p=float(cfg.get("soft_top_p", self.top_p)),
                    )
                else:
                    soft_embedding = self._soft_token_embedding(
                        last_logits,
                        top_n=max(2, int(cfg.get("soft_top_n", 4))),
                        candidate_strategy=str(cfg.get("candidate_strategy", "topk")),
                        top_p=float(cfg.get("soft_top_p", self.top_p)),
                    )
                anchor_scale = float(cfg.get("anchor_scale", 0.0))
                if anchor_scale > 0.0:
                    anchored_embedding = (1.0 - anchor_scale) * soft_embedding + anchor_scale * anchor
                    anchor_mask = enter_soft.unsqueeze(-1)
                    soft_embedding = torch.where(anchor_mask, anchored_embedding, soft_embedding)
                use_soft_mask = use_soft_feedback.unsqueeze(-1)
                next_embedding = torch.where(use_soft_mask, soft_embedding, discrete_embedding)
            anchor_injected = enter_soft & (float(cfg.get("anchor_scale", 0.0)) > 0.0)

            token_embeddings = torch.cat([token_embeddings, next_embedding.unsqueeze(1)], dim=1)
            sampled_indices.append(next_indices.squeeze(-1).detach().cpu())
            step_entropies.append(entropy.detach().cpu())
            step_top1_probs.append(top1_prob.detach().cpu())
            step_top1_margins.append(top1_margin.detach().cpu())
            if self._last_tgca_gate_mean is not None:
                step_tgca_gate_mean.append(self._last_tgca_gate_mean[:, -1].clone())
            else:
                step_tgca_gate_mean.append(torch.zeros_like(entropy.detach().cpu()))
            step_soft_feedback.append(use_soft_feedback.detach().cpu())
            step_soft_entry.append(enter_soft.detach().cpu())
            step_anchor_injected.append(anchor_injected.detach().cpu())
            step_forced_commit.append(force_commit_next.detach().cpu())
            if dynamic_top_n is not None:
                step_dynamic_top_n.append(dynamic_top_n.detach().cpu())

            new_hold_remaining = torch.clamp(hold_remaining - 1, min=0)
            persistence_window = max(0, int(cfg.get("persistence_window", 0)))
            if persistence_window > 0:
                new_hold_remaining = torch.where(
                    enter_soft,
                    torch.full_like(new_hold_remaining, persistence_window),
                    new_hold_remaining,
                )
                if use_dynamic_entropy:
                    still_uncertain = use_soft_feedback & (entropy >= float(cfg.get("dynamic_entropy_low_threshold", 0.0)))
                else:
                    still_uncertain = use_soft_feedback & (entropy >= float(threshold))
                new_hold_remaining = torch.where(
                    still_uncertain,
                    torch.maximum(new_hold_remaining, torch.ones_like(new_hold_remaining)),
                    new_hold_remaining,
                )
            hold_remaining = new_hold_remaining

            if cfg.get("delayed_commitment", False):
                next_soft = hold_remaining > 0
                force_commit_next = use_soft_feedback & (~next_soft)
            else:
                force_commit_next = torch.zeros_like(force_commit_next)

        self._last_generation_diagnostics = {
            "entropy": torch.stack(step_entropies, dim=1),
            "top1_prob": torch.stack(step_top1_probs, dim=1),
            "top1_margin": torch.stack(step_top1_margins, dim=1),
            "tgca_gate_mean": torch.stack(step_tgca_gate_mean, dim=1),
            "sampled_indices": torch.stack(sampled_indices, dim=1),
            "soft_feedback": torch.stack(step_soft_feedback, dim=1),
            "soft_entry": torch.stack(step_soft_entry, dim=1),
            "anchor_injected": torch.stack(step_anchor_injected, dim=1),
            "forced_commit": torch.stack(step_forced_commit, dim=1),
        }
        if len(step_dynamic_top_n) > 0:
            self._last_generation_diagnostics["dynamic_top_n"] = torch.stack(step_dynamic_top_n, dim=1)
        return torch.stack(sampled_indices, dim=1).to(context.device)

    def _generate_adaptive_levelwise_indices(self, context, sampling_mode: str, tgca_condition: Optional[Dict[str, torch.Tensor]] = None):
        cfg = self._adaptive_decoding
        threshold = cfg.get("entropy_threshold", None)
        use_dynamic_entropy = bool(cfg.get("dynamic_entropy_enabled", False))
        if threshold is None and (not use_dynamic_entropy):
            return self._generate_standard_indices(context, sampling_mode=sampling_mode)

        batch_size = context.shape[0]
        token_embeddings = self.tok_emb(
            torch.ones((batch_size, 1), device=self.device, dtype=torch.long) * self.start_token
        )
        sampled_indices = []
        step_entropies = []
        step_top1_probs = []
        step_top1_margins = []
        step_tgca_gate_mean = []
        step_soft_feedback = []
        step_soft_entry = []
        step_anchor_injected = []
        step_forced_commit = []
        step_dynamic_top_n = []

        hold_remaining = torch.zeros(batch_size, device=self.device, dtype=torch.long)
        force_commit_next = torch.zeros(batch_size, device=self.device, dtype=torch.bool)
        anchor = self._context_anchor(context)

        for step_idx in range(self.block_size):
            logits = self.forward_with_token_embeddings(token_embeddings, context, tgca_condition=tgca_condition)
            entropy, top1_prob, top1_margin = self._levelwise_last_step_stats(logits)

            current_soft = hold_remaining > 0
            boundary_gate = (step_idx == 0) if cfg.get("boundary_only", True) else True
            trigger = torch.zeros_like(current_soft)
            dynamic_top_n = None
            if boundary_gate:
                if use_dynamic_entropy:
                    dynamic_trigger, dynamic_top_n = self._dynamic_entropy_policy(entropy)
                    trigger = dynamic_trigger
                elif threshold is not None:
                    trigger = entropy >= float(threshold)
            enter_soft = trigger & (~current_soft)
            use_soft_feedback = current_soft | enter_soft

            next_indices = self._next_indices_from_level_logits(logits, greedy=(sampling_mode == "greedy"))
            discrete_embedding = self.tok_emb(next_indices).squeeze(1)
            next_embedding = discrete_embedding

            if cfg.get("trigger_only", False):
                use_soft_feedback = torch.zeros_like(use_soft_feedback)

            if use_soft_feedback.any():
                soft_embedding = self._levelwise_soft_feedback_embedding(logits, dynamic_top_n=dynamic_top_n)
                anchor_scale = float(cfg.get("anchor_scale", 0.0))
                if anchor_scale > 0.0:
                    anchored_embedding = (1.0 - anchor_scale) * soft_embedding + anchor_scale * anchor
                    anchor_mask = enter_soft.unsqueeze(-1)
                    soft_embedding = torch.where(anchor_mask, anchored_embedding, soft_embedding)
                use_soft_mask = use_soft_feedback.unsqueeze(-1)
                next_embedding = torch.where(use_soft_mask, soft_embedding, discrete_embedding)
            anchor_injected = enter_soft & (float(cfg.get("anchor_scale", 0.0)) > 0.0)

            token_embeddings = torch.cat([token_embeddings, next_embedding.unsqueeze(1)], dim=1)
            sampled_indices.append(next_indices.squeeze(-1).detach().cpu())
            step_entropies.append(entropy.detach().cpu())
            step_top1_probs.append(top1_prob.detach().cpu())
            step_top1_margins.append(top1_margin.detach().cpu())
            if self._last_tgca_gate_mean is not None:
                step_tgca_gate_mean.append(self._last_tgca_gate_mean[:, -1].clone())
            else:
                step_tgca_gate_mean.append(torch.zeros_like(entropy.detach().cpu()))
            step_soft_feedback.append(use_soft_feedback.detach().cpu())
            step_soft_entry.append(enter_soft.detach().cpu())
            step_anchor_injected.append(anchor_injected.detach().cpu())
            step_forced_commit.append(force_commit_next.detach().cpu())
            if dynamic_top_n is not None:
                step_dynamic_top_n.append(dynamic_top_n.detach().cpu())

            new_hold_remaining = torch.clamp(hold_remaining - 1, min=0)
            persistence_window = max(0, int(cfg.get("persistence_window", 0)))
            if persistence_window > 0:
                new_hold_remaining = torch.where(
                    enter_soft,
                    torch.full_like(new_hold_remaining, persistence_window),
                    new_hold_remaining,
                )
                if use_dynamic_entropy:
                    still_uncertain = use_soft_feedback & (entropy >= float(cfg.get("dynamic_entropy_low_threshold", 0.0)))
                else:
                    still_uncertain = use_soft_feedback & (entropy >= float(threshold))
                new_hold_remaining = torch.where(
                    still_uncertain,
                    torch.maximum(new_hold_remaining, torch.ones_like(new_hold_remaining)),
                    new_hold_remaining,
                )
            hold_remaining = new_hold_remaining

            if cfg.get("delayed_commitment", False):
                next_soft = hold_remaining > 0
                force_commit_next = use_soft_feedback & (~next_soft)
            else:
                force_commit_next = torch.zeros_like(force_commit_next)

        self._last_generation_diagnostics = {
            "entropy": torch.stack(step_entropies, dim=1),
            "top1_prob": torch.stack(step_top1_probs, dim=1),
            "top1_margin": torch.stack(step_top1_margins, dim=1),
            "tgca_gate_mean": torch.stack(step_tgca_gate_mean, dim=1),
            "sampled_indices": torch.stack(sampled_indices, dim=1),
            "soft_feedback": torch.stack(step_soft_feedback, dim=1),
            "soft_entry": torch.stack(step_soft_entry, dim=1),
            "anchor_injected": torch.stack(step_anchor_injected, dim=1),
            "forced_commit": torch.stack(step_forced_commit, dim=1),
        }
        if len(step_dynamic_top_n) > 0:
            self._last_generation_diagnostics["dynamic_top_n"] = torch.stack(step_dynamic_top_n, dim=1)
        return torch.stack(sampled_indices, dim=1).to(context.device)

    def get_indices_top_k(self, context, codebook_size, tgca_condition: Optional[Dict[str, torch.Tensor]] = None):
        del codebook_size
        self.clear_generation_diagnostics()
        sampling_mode = getattr(self, "sampling_mode", "topk")
        if self.is_levelwise and self._adaptive_decoding.get("enabled", False):
            return self._generate_adaptive_levelwise_indices(context, sampling_mode=sampling_mode, tgca_condition=tgca_condition)
        if self.is_levelwise:
            return self._generate_standard_indices(context, sampling_mode="topk", tgca_condition=tgca_condition)
        if not self._adaptive_decoding.get("enabled", False):
            return self._generate_standard_indices(context, sampling_mode=sampling_mode, tgca_condition=tgca_condition)
        return self._generate_adaptive_packed_indices(context, sampling_mode=sampling_mode, tgca_condition=tgca_condition)

    def get_indices_greedy(self, context, codebook_size, tgca_condition: Optional[Dict[str, torch.Tensor]] = None):
        del codebook_size
        self.clear_generation_diagnostics()
        if self.is_levelwise and self._adaptive_decoding.get("enabled", False):
            return self._generate_adaptive_levelwise_indices(context, sampling_mode="greedy", tgca_condition=tgca_condition)
        if self.is_levelwise or (not self._adaptive_decoding.get("enabled", False)):
            return self._generate_standard_indices(context, sampling_mode="greedy", tgca_condition=tgca_condition)
        return self._generate_adaptive_packed_indices(context, sampling_mode="greedy", tgca_condition=tgca_condition)


def top_k_sampling(logits, k, temperature=1.0):
    scaled_logits = logits / temperature
    top_values, top_indices = torch.topk(scaled_logits, k, dim=-1)
    top_probs = torch.softmax(top_values, dim=-1)
    sampled_indices = torch.multinomial(top_probs, num_samples=1, replacement=True)
    original_indices = top_indices.gather(-1, sampled_indices)
    return original_indices


def top_p_probs(logits, p=0.9, temperature=1.0):
    scaled_logits = logits / max(float(temperature), 1e-6)
    probs = torch.softmax(scaled_logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_remove = cumulative_probs > float(p)
    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
    sorted_remove[..., 0] = False
    sorted_keep = ~sorted_remove
    filtered_sorted_probs = sorted_probs * sorted_keep
    filtered_probs = torch.zeros_like(probs)
    filtered_probs.scatter_(dim=-1, index=sorted_indices, src=filtered_sorted_probs)
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return filtered_probs


def top_p_sampling(logits, p=0.9, temperature=1.0):
    filtered_probs = top_p_probs(logits, p=p, temperature=temperature)
    return torch.multinomial(filtered_probs, num_samples=1, replacement=True)
