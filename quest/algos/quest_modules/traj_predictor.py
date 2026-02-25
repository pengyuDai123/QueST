import math

import torch
from torch import nn

from quest.algos.utils.mlp_proj import MLPProj


def _build_sincos_1d_pos(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if length <= 0:
        return torch.zeros(1, 0, dim, device=device, dtype=dtype)
    position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class TrajectoryMLPPredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        traj_len: int,
        traj_dim: int | None = None,
        traj_num_points: int | None = None,
        point_dim: int = 2,
        hidden_dim: int = 512,
        num_layers: int = 3,
        dropout: float = 0.0,
        predict_delta: bool = False,
    ):
        super().__init__()
        assert traj_len >= 1
        self.traj_len = traj_len
        self.traj_num_points = traj_num_points
        self.point_dim = point_dim
        if traj_num_points is not None:
            assert traj_num_points >= 1
            assert point_dim >= 1
            self.traj_dim = traj_num_points * point_dim
        else:
            assert traj_dim is not None and traj_dim >= 1
            self.traj_dim = traj_dim
        self.predict_delta = predict_delta

        self.mlp = MLPProj(
            input_size=2 * embed_dim,
            output_size=traj_len * self.traj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, task_emb, obs_emb, start_state=None):
        """
        Args:
            task_emb: (B, E) or (B, 1, E)
            obs_emb: (B, T, E)
            start_state: optional state used when predict_delta=True
        Returns:
            traj:
              - (B, traj_len, traj_dim), or
              - (B, traj_len, traj_num_points, point_dim) when traj_num_points is set.
        """
        if task_emb.dim() == 3:
            task_emb = task_emb.squeeze(1)
        if obs_emb.dim() != 3:
            raise ValueError(f"Expected obs_emb rank-3, got shape {tuple(obs_emb.shape)}")

        obs_vec = obs_emb.mean(dim=1)
        x = torch.cat([task_emb, obs_vec], dim=-1)
        out = self.mlp(x)
        traj = out.view(-1, self.traj_len, self.traj_dim)
        if self.traj_num_points is not None:
            traj = traj.view(-1, self.traj_len, self.traj_num_points, self.point_dim)

        if self.predict_delta:
            if start_state is None:
                raise ValueError("start_state required when predict_delta=True")
            if self.traj_num_points is None:
                if start_state.dim() != 2:
                    raise ValueError(
                        f"Expected start_state shape (B, {self.traj_dim}), got {tuple(start_state.shape)}"
                    )
                traj = traj + start_state.unsqueeze(1)
            else:
                if start_state.dim() != 3:
                    raise ValueError(
                        f"Expected start_state shape (B, {self.traj_num_points}, {self.point_dim}), "
                        f"got {tuple(start_state.shape)}"
                    )
                traj = traj + start_state.unsqueeze(1)
        return traj


class TrajectoryTransformerPredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        traj_len: int,
        traj_dim: int | None = None,
        traj_num_points: int | None = None,
        point_dim: int = 2,
        num_layers: int = 6,
        num_heads: int = 6,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        activation: str = "gelu",
        predict_delta: bool = False,
    ):
        super().__init__()
        assert traj_len >= 1
        assert embed_dim >= 1
        assert num_layers >= 1
        assert num_heads >= 1
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.traj_len = traj_len
        self.traj_num_points = traj_num_points
        self.point_dim = point_dim
        if traj_num_points is not None:
            assert traj_num_points >= 1
            assert point_dim >= 1
            self.traj_dim = traj_num_points * point_dim
        else:
            assert traj_dim is not None and traj_dim >= 1
            self.traj_dim = traj_dim

        if ffn_dim is None:
            ffn_dim = 4 * embed_dim
        assert ffn_dim >= embed_dim
        decoder_dropout = max(float(dropout), float(attn_dropout))

        self.query_tokens = nn.Parameter(torch.zeros(1, traj_len, embed_dim))
        self.query_pos = nn.Parameter(torch.zeros(1, traj_len, embed_dim))
        self.task_token_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=decoder_dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embed_dim),
        )

        self.context_norm = nn.LayerNorm(embed_dim)
        self.query_norm = nn.LayerNorm(embed_dim)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.input_drop = nn.Dropout(dropout)
        self.output_proj = nn.Linear(embed_dim, self.traj_dim)
        self.predict_delta = predict_delta

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.query_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.task_token_pos, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def _build_memory(self, task_emb: torch.Tensor, obs_emb: torch.Tensor) -> torch.Tensor:
        batch_size, obs_len, embed_dim = obs_emb.shape
        obs_pos = _build_sincos_1d_pos(
            length=obs_len,
            dim=embed_dim,
            device=obs_emb.device,
            dtype=obs_emb.dtype,
        ).expand(batch_size, -1, -1)
        task_pos = self.task_token_pos.expand(batch_size, -1, -1).to(dtype=obs_emb.dtype)
        memory = torch.cat([task_emb.unsqueeze(1), obs_emb], dim=1)
        memory = memory + torch.cat([task_pos, obs_pos], dim=1)
        memory = self.input_drop(memory)
        memory = self.context_norm(memory)
        return memory

    def forward(self, task_emb, obs_emb, start_state=None):
        """
        Args:
            task_emb: (B, E) or (B, 1, E)
            obs_emb: (B, T_obs, E)
            start_state: optional state used when predict_delta=True
        Returns:
            traj:
              - (B, traj_len, traj_dim), or
              - (B, traj_len, traj_num_points, point_dim) when traj_num_points is set.
        """
        if task_emb.dim() == 3:
            task_emb = task_emb.squeeze(1)
        if task_emb.dim() != 2:
            raise ValueError(f"Expected task_emb rank-2/3, got shape {tuple(task_emb.shape)}")
        if obs_emb.dim() != 3:
            raise ValueError(f"Expected obs_emb rank-3, got shape {tuple(obs_emb.shape)}")

        batch_size = obs_emb.shape[0]
        memory = self._build_memory(task_emb=task_emb, obs_emb=obs_emb)

        query = self.query_tokens.expand(batch_size, -1, -1)
        query = query + self.query_pos.expand(batch_size, -1, -1)
        query = self.input_drop(query)
        query = self.query_norm(query)

        dec_out = self.decoder(tgt=query, memory=memory)
        dec_out = self.out_norm(dec_out)
        traj = self.output_proj(dec_out).view(-1, self.traj_len, self.traj_dim)
        if self.traj_num_points is not None:
            traj = traj.view(-1, self.traj_len, self.traj_num_points, self.point_dim)

        if self.predict_delta:
            if start_state is None:
                raise ValueError("start_state required when predict_delta=True")
            if self.traj_num_points is None:
                if start_state.dim() != 2:
                    raise ValueError(
                        f"Expected start_state shape (B, {self.traj_dim}), got {tuple(start_state.shape)}"
                    )
                traj = traj + start_state.unsqueeze(1)
            else:
                if start_state.dim() != 3:
                    raise ValueError(
                        f"Expected start_state shape (B, {self.traj_num_points}, {self.point_dim}), "
                        f"got {tuple(start_state.shape)}"
                    )
                traj = traj + start_state.unsqueeze(1)
        return traj
