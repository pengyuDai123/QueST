from torch import nn
from positional_encodings.torch_encodings import PositionalEncoding1D, Summer

from quest.algos.utils.mlp_proj import MLPProj


class TrajectoryEncoder(nn.Module):
    def __init__(
        self,
        traj_dim: int,
        embed_dim: int,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_positional_encoding: bool = True,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embed_dim

        self.proj = MLPProj(
            input_size=traj_dim,
            output_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.add_positional_emb = (
            Summer(PositionalEncoding1D(embed_dim)) if use_positional_encoding else None
        )
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, traj):
        """
        Args:
            traj: (B, T, D) or (B, T, N, Dp) where N points are flattened.
        Returns:
            traj_tokens: (B, T, embed_dim)
        """
        if traj.dim() == 4:
            b, t, n, dp = traj.shape
            traj = traj.reshape(b, t, n * dp)
        elif traj.dim() != 3:
            raise ValueError(f"Expected traj of rank 3 or 4, got shape {tuple(traj.shape)}")

        b, t, d = traj.shape
        x = traj.reshape(b * t, d)
        x = self.proj(x).reshape(b, t, -1)
        if self.add_positional_emb is not None:
            x = self.add_positional_emb(x)
        x = self.drop(x)
        x = self.ln(x)
        return x

