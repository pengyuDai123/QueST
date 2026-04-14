import torch
from torch import nn


class ActionResidualRefiner(nn.Module):
    def __init__(
        self,
        action_dim: int,
        context_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout: float = 0.1,
        residual_scale: float = 0.25,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.residual_scale = float(residual_scale)

        layers = []
        in_dim = self.action_dim + self.context_dim
        for layer_idx in range(max(n_layers - 1, 1)):
            layers.append(nn.Linear(in_dim if layer_idx == 0 else hidden_dim, hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim if n_layers > 1 else in_dim, self.action_dim))
        self.mlp = nn.Sequential(*layers)

    def _pool_context(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim == 3:
            return context.mean(dim=1)
        if context.ndim == 2:
            return context
        raise ValueError(f"Unexpected context rank: {context.ndim}")

    def forward(self, coarse_actions: torch.Tensor, context: torch.Tensor):
        pooled_context = self._pool_context(context)
        context_tokens = pooled_context.unsqueeze(1).expand(-1, coarse_actions.shape[1], -1)
        refiner_input = torch.cat([coarse_actions, context_tokens], dim=-1)
        residual = torch.tanh(self.mlp(refiner_input)) * self.residual_scale
        refined_actions = coarse_actions + residual
        return refined_actions, residual
