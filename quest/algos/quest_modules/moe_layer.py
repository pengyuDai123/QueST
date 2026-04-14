import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TransformerMoE(nn.Module):
    """MoE-FFN adapted for QueST's token backbone blocks."""

    def __init__(
        self,
        num_experts: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        top_k: int,
        dropout: float = 0.1,
        router_hidden_dim: Optional[int] = None,
        router_context_dim: int = 0,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.top_k = max(1, min(int(top_k), self.num_experts))
        self.router_hidden_dim = int(router_hidden_dim or max(self.input_dim // 2, 1))
        self.router_context_dim = int(max(router_context_dim, 0))

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.input_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, self.output_dim),
                )
                for _ in range(self.num_experts)
            ]
        )
        self.gate = nn.Sequential(
            nn.Linear(self.input_dim + self.router_context_dim, self.router_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.router_hidden_dim, self.num_experts),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, router_context: Optional[torch.Tensor] = None):
        batch_size, seq_len, dim = x.shape
        if self.router_context_dim > 0:
            if router_context is None:
                router_context = torch.zeros(
                    batch_size,
                    seq_len,
                    self.router_context_dim,
                    device=x.device,
                    dtype=x.dtype,
                )
            gate_input = torch.cat([x, router_context], dim=-1)
        else:
            gate_input = x
        gate_logits = self.gate(gate_input)
        gate_probs = F.softmax(gate_logits, dim=-1)

        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        x_flat = x.reshape(-1, dim)
        output_flat = torch.zeros(
            x_flat.shape[0],
            self.output_dim,
            device=x.device,
            dtype=x.dtype,
        )
        top_k_indices_flat = top_k_indices.reshape(-1, self.top_k)
        top_k_probs_flat = top_k_probs.reshape(-1, self.top_k)

        for rank_idx in range(self.top_k):
            current_indices = top_k_indices_flat[:, rank_idx]
            current_probs = top_k_probs_flat[:, rank_idx].unsqueeze(-1)
            for expert_idx in range(self.num_experts):
                mask = current_indices == expert_idx
                if not mask.any():
                    continue
                expert_input = x_flat[mask]
                expert_output = self.experts[expert_idx](expert_input)
                output_flat[mask] += current_probs[mask] * expert_output

        combined_output = output_flat.reshape(batch_size, seq_len, self.output_dim)

        mean_router_probs = gate_probs.mean(dim=(0, 1))
        router_entropy = (
            -(gate_probs * torch.log(gate_probs.clamp_min(1e-8))).sum(dim=-1).mean()
        )
        load_balance_loss = torch.sum(
            mean_router_probs * torch.log(mean_router_probs * self.num_experts + 1e-8)
        )
        z_loss = torch.mean(gate_logits.pow(2))
        aux = {
            "router_probs_mean": mean_router_probs.detach(),
            "router_entropy": router_entropy.detach(),
            "load_balance_loss": load_balance_loss,
            "z_loss": z_loss,
        }
        return combined_output, aux
