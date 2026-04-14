from typing import List, Optional, Sequence, Union

from torch import nn
import torch
import inspect
from positional_encodings.torch_encodings import PositionalEncoding1D, Summer


TensorOrList = Union[torch.Tensor, List[torch.Tensor]]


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

        if self.prediction_mode not in {"packed", "level"}:
            raise ValueError(f"Unsupported prediction_mode: {self.prediction_mode}")

        self.tok_emb = nn.Embedding(self.input_vocab_size + 1, n_embd)
        self.add_positional_emb = Summer(PositionalEncoding1D(n_embd))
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

        self.head = None
        self.level_heads = None
        self.levels = None
        self.register_buffer("level_sizes", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("level_basis", torch.empty(0, dtype=torch.long), persistent=False)

        if self.prediction_mode == "packed":
            self.head = nn.Linear(n_embd, self.output_vocab_size)
        elif levels is not None:
            self.configure_levels(levels)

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
            [nn.Linear(self.n_embd, int(level)) for level in parsed_levels]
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

    def forward(self, idx, context) -> TensorOrList:
        x = self.tok_emb(idx)
        x = self.add_positional_emb(x)
        x = torch.cat([context, x], dim=1)
        x = self.drop(x)
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
        if self._decoder_supports_is_causal(self.decoder):
            x = self.decoder(x, mask=mask, is_causal=True)
        else:
            x = self.decoder(x, mask=mask)
        x = x[:, context.size(1):, :]
        x = self.lnf(x)
        if not self.is_levelwise:
            return self.head(x)

        self._ensure_levelwise_ready()
        return [head(x) for head in self.level_heads]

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

    def get_indices_top_k(self, context, codebook_size):
        del codebook_size
        x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
        for _ in range(self.block_size):
            logits = self.forward(x, context)
            if self.is_levelwise:
                next_indices = self._next_indices_from_level_logits(logits, greedy=False)
            else:
                next_indices = top_k_sampling(logits[:, -1, :self.output_vocab_size], self.beam_size, self.temperature)
            x = torch.cat([x, next_indices], dim=1)
        return x[:, 1:]

    def get_indices_greedy(self, context, codebook_size):
        del codebook_size
        x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
        for _ in range(self.block_size):
            logits = self.forward(x, context)
            if self.is_levelwise:
                next_indices = self._next_indices_from_level_logits(logits, greedy=True)
            else:
                next_indices = torch.argmax(logits[:, -1, :self.output_vocab_size], dim=-1, keepdim=True)
            x = torch.cat([x, next_indices], dim=1)
        return x[:, 1:]


def top_k_sampling(logits, k, temperature=1.0):
    scaled_logits = logits / temperature
    top_values, top_indices = torch.topk(scaled_logits, k, dim=-1)
    top_probs = torch.softmax(top_values, dim=-1)
    sampled_indices = torch.multinomial(top_probs, num_samples=1, replacement=True)
    original_indices = top_indices.gather(-1, sampled_indices)
    return original_indices
