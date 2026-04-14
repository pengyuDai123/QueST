import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from quest.algos.quest_modules.moe_layer import TransformerMoE
from quest.algos.quest_modules.transfomer_moe import QueSTSoftMoE


def _activation_fn(name: str):
    if name == "relu":
        return nn.ReLU()
    return nn.GELU()


class LearnableTGCAAdapter(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.token_norm = nn.LayerNorm(d_model)
        self.cond_norm = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.value = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        condition: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        token_hidden = self.token_norm(hidden)
        cond_hidden = self.cond_norm(condition)
        gate = torch.sigmoid(self.gate(torch.cat([token_hidden, cond_hidden], dim=-1)))
        delta = self.out(gate * self.value(cond_hidden))
        if mask is not None:
            delta = delta * mask.unsqueeze(-1).to(delta.dtype)
            gate_mean = (gate.mean(dim=-1) * mask.to(gate.dtype)).sum() / mask.to(gate.dtype).sum().clamp_min(1.0)
        else:
            gate_mean = gate.mean()
        return hidden + self.dropout(delta), {
            "tgca_gate_mean": gate_mean.detach(),
        }


class SkillGPTTransformerBlock(nn.Module):
    """Self-attention block with either dense FFN or MoE-FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        batch_first: bool = True,
        norm_first: bool = True,
        use_moe_ffn: bool = False,
        moe_variant: str = "topk",
        moe_num_experts: int = 4,
        moe_top_k: int = 2,
        moe_router_hidden_dim: Optional[int] = None,
        moe_num_slots: Optional[int] = None,
        moe_router_context_dim: int = 0,
        use_tgca: bool = False,
        tgca_hidden_dim: Optional[int] = None,
        tgca_dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_first = bool(norm_first)
        self.use_moe_ffn = bool(use_moe_ffn)
        self.moe_variant = str(moe_variant)
        self.use_tgca = bool(use_tgca)

        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=batch_first,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if self.use_moe_ffn:
            if self.moe_variant == "soft":
                self.moe_ffn = QueSTSoftMoE(
                    dim=d_model,
                    num_experts=moe_num_experts,
                    num_slots=int(moe_num_slots or max(1, moe_num_experts)),
                    expert_mult=dim_feedforward / float(d_model),
                    dropout=dropout,
                )
            else:
                self.moe_ffn = TransformerMoE(
                    num_experts=moe_num_experts,
                    input_dim=d_model,
                    hidden_dim=dim_feedforward,
                    output_dim=d_model,
                    top_k=moe_top_k,
                    dropout=dropout,
                    router_hidden_dim=moe_router_hidden_dim,
                    router_context_dim=moe_router_context_dim,
                )
            self.linear1 = None
            self.linear2 = None
            self.activation = None
            self.ffn_dropout = None
        else:
            self.moe_ffn = None
            self.linear1 = nn.Linear(d_model, dim_feedforward)
            self.linear2 = nn.Linear(dim_feedforward, d_model)
            self.activation = _activation_fn(activation)
            self.ffn_dropout = nn.Dropout(dropout)
        if self.use_tgca:
            self.tgca_adapter = LearnableTGCAAdapter(
                d_model=d_model,
                hidden_dim=int(tgca_hidden_dim or d_model),
                dropout=float(tgca_dropout),
            )
        else:
            self.tgca_adapter = None

    def _dense_ffn(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.linear1(x)
        hidden = self.activation(hidden)
        hidden = self.ffn_dropout(hidden)
        return self.linear2(hidden)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        return_aux: bool = False,
        router_context: Optional[torch.Tensor] = None,
        tgca_context: Optional[torch.Tensor] = None,
        tgca_mask: Optional[torch.Tensor] = None,
    ):
        aux: Dict[str, Any] = {}
        if self.norm_first:
            x_norm = self.norm1(x)
            attn_out, _ = self.self_attn(
                x_norm,
                x_norm,
                x_norm,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
            )
            x = x + self.dropout1(attn_out)
            if self.tgca_adapter is not None and tgca_context is not None:
                x, tgca_aux = self.tgca_adapter(x, tgca_context, mask=tgca_mask)
                aux.update(tgca_aux)
            x_norm = self.norm2(x)
            if self.use_moe_ffn:
                ffn_out, ffn_aux = self.moe_ffn(x_norm, router_context=router_context)
                aux.update(ffn_aux)
            else:
                ffn_out = self._dense_ffn(x_norm)
            x = x + self.dropout2(ffn_out)
        else:
            attn_out, _ = self.self_attn(
                x,
                x,
                x,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
            )
            x = self.norm1(x + self.dropout1(attn_out))
            if self.tgca_adapter is not None and tgca_context is not None:
                x, tgca_aux = self.tgca_adapter(x, tgca_context, mask=tgca_mask)
                aux.update(tgca_aux)
            if self.use_moe_ffn:
                ffn_out, ffn_aux = self.moe_ffn(x, router_context=router_context)
                aux.update(ffn_aux)
            else:
                ffn_out = self._dense_ffn(x)
            x = self.norm2(x + self.dropout2(ffn_out))
        if return_aux:
            return x, aux
        return x


class SkillGPTDecoderStack(nn.Module):
    def __init__(self, layers: List[SkillGPTTransformerBlock], norm: Optional[nn.Module] = None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for layer in layers])
        self.norm = norm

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
            if torch.is_tensor(values[0]):
                if key in {"load_balance_loss", "z_loss"}:
                    aggregated[key] = sum(values)
                else:
                    aggregated[key] = torch.stack(values, dim=0).mean(dim=0)
            else:
                aggregated[key] = sum(values) / len(values)
        return aggregated

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        return_aux: bool = False,
        router_context: Optional[torch.Tensor] = None,
        tgca_context: Optional[torch.Tensor] = None,
        tgca_mask: Optional[torch.Tensor] = None,
    ):
        aux_list: List[Dict[str, Any]] = []
        output = x
        for layer in self.layers:
            if return_aux:
                output, aux = layer(
                    output,
                    src_mask=mask,
                    src_key_padding_mask=src_key_padding_mask,
                    is_causal=is_causal,
                    return_aux=True,
                    router_context=router_context,
                    tgca_context=tgca_context,
                    tgca_mask=tgca_mask,
                )
                if len(aux) > 0:
                    aux_list.append(aux)
            else:
                output = layer(
                    output,
                    src_mask=mask,
                    src_key_padding_mask=src_key_padding_mask,
                    is_causal=is_causal,
                    return_aux=False,
                    router_context=router_context,
                    tgca_context=tgca_context,
                    tgca_mask=tgca_mask,
                )
        if self.norm is not None:
            output = self.norm(output)
        if return_aux:
            return output, self.aggregate_auxiliary_dicts(aux_list)
        return output
