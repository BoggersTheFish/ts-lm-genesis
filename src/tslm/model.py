"""A conventional decoder transformer shared by both Genesis v0 arms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig


@dataclass
class DecoderOutput:
    """Model outputs; auxiliary fields are absent from the baseline arm."""

    logits: Tensor
    hidden_states: Tensor
    verifier_logits: Tensor | None = None
    tension_logits: Tensor | None = None


class CausalSelfAttention(nn.Module):
    """Full causal softmax attention using PyTorch's SDPA implementation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.projection = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden)
        query, key, value = qkv.chunk(3, dim=-1)

        def split_heads(value: Tensor) -> Tensor:
            return value.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.residual_dropout(self.projection(attended))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.dropout(self.down(F.gelu(self.up(hidden), approximate="tanh")))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model, elementwise_affine=True)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.d_model, elementwise_affine=True)
        self.feed_forward = FeedForward(config)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class GenesisDecoder(nn.Module):
    """Decoder trunk with optional small verifier/tension prediction heads.

    Both experimental arms instantiate the exact same token embedding,
    positions, blocks, final normalization, and tied language-model head. The
    TS arm adds only the explicitly reported auxiliary heads below.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model, elementwise_affine=True)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        # Initialize the shared trunk before auxiliary modules are constructed;
        # their constructors consume RNG values and must not perturb matched
        # baseline initialization.
        self.apply(self._initialize)
        self.lm_head.weight = self.token_embedding.weight

        # These are created after the shared trunk, keeping seed-matched trunk
        # initialization identical between baseline and TS-objective arms.
        self.verifier_head: nn.Linear | None = None
        self.tension_head: nn.Linear | None = None
        if config.auxiliary_heads:
            self.verifier_head = nn.Linear(
                config.d_model, config.verifier_classes, bias=True
            )
            self.tension_head = nn.Linear(config.d_model, 1, bias=True)
            self._initialize(self.verifier_head)
            self._initialize(self.tension_head)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: Tensor) -> DecoderOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        _, length = input_ids.shape
        if length > self.config.context_length:
            raise ValueError(
                f"sequence length {length} exceeds context "
                f"{self.config.context_length}"
            )
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.embedding_dropout(
            self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        )
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return DecoderOutput(
            logits=self.lm_head(hidden),
            hidden_states=hidden,
            verifier_logits=(
                self.verifier_head(hidden) if self.verifier_head is not None else None
            ),
            tension_logits=(
                self.tension_head(hidden).squeeze(-1)
                if self.tension_head is not None
                else None
            ),
        )

    def parameter_counts(self) -> dict[str, int]:
        """Return unique trainable parameter counts by shared/auxiliary scope."""

        auxiliary_names = ("verifier_head.", "tension_head.")
        seen: set[int] = set()
        shared = auxiliary = 0
        for name, parameter in self.named_parameters():
            if id(parameter) in seen or not parameter.requires_grad:
                continue
            seen.add(id(parameter))
            count = parameter.numel()
            if name.startswith(auxiliary_names):
                auxiliary += count
            else:
                shared += count
        return {"shared": shared, "auxiliary": auxiliary, "total": shared + auxiliary}

    def shared_state_dict(self) -> dict[str, Tensor]:
        return {
            name: value
            for name, value in self.state_dict().items()
            if not name.startswith(("verifier_head.", "tension_head."))
        }


def model_summary(config: ModelConfig) -> dict[str, Any]:
    model = GenesisDecoder(config)
    return {
        "config": config.__dict__,
        "parameters": model.parameter_counts(),
        "attention": "full_causal_softmax_sdpa",
        "weight_tying": "token_embedding=lm_head",
    }
