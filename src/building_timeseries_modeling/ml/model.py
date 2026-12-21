"""Small configurable dense networks for static and temporal inputs."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ..features import ModelInputs
from .config import ArchitectureConfig, DenseStackConfig


class DenseBlock(nn.Module):
    def __init__(self, incoming: int, outgoing: int, config: DenseStackConfig):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(incoming, outgoing),
            nn.LayerNorm(outgoing) if config.layer_norm else nn.Identity(),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout else nn.Identity(),
        )
        self.skip = (
            nn.Identity()
            if incoming == outgoing and config.residual != "none"
            else nn.Linear(incoming, outgoing, bias=False)
            if config.residual == "projected"
            else None
        )

    def forward(self, values: Tensor) -> Tensor:
        result = self.body(values)
        return result if self.skip is None else result + self.skip(values)


class TwoLinearBlock(nn.Module):
    """Pre-normalized correction branch with an optional dimension-matching skip."""

    def __init__(self, incoming: int, outgoing: int, config: DenseStackConfig):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(incoming) if config.layer_norm else nn.Identity(),
            nn.Linear(incoming, outgoing),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout else nn.Identity(),
            nn.Linear(outgoing, outgoing),
            nn.Dropout(config.dropout) if config.dropout else nn.Identity(),
        )
        self.skip = (
            nn.Identity()
            if incoming == outgoing and config.residual != "none"
            else nn.Linear(incoming, outgoing, bias=False)
            if config.residual == "projected"
            else None
        )

    def forward(self, values: Tensor) -> Tensor:
        result = self.body(values)
        return result if self.skip is None else result + self.skip(values)


class DenseStack(nn.Module):
    def __init__(self, incoming: int, config: DenseStackConfig | None):
        super().__init__()
        blocks = []
        if config is not None:
            block_type = DenseBlock if config.block == "single_linear" else TwoLinearBlock
            for width in config.widths:
                blocks.append(block_type(incoming, width, config))
                incoming = width
        self.blocks = nn.Sequential(*blocks)
        self.output_norm = (
            nn.LayerNorm(incoming)
            if config is not None and config.block == "two_linear" and config.layer_norm and blocks
            else nn.Identity()
        )
        self.output_width = incoming

    def forward(self, values: Tensor) -> Tensor:
        return self.output_norm(self.blocks(values))


class TimeseriesMLP(nn.Module):
    """Accept normalized static [B,F], dynamic [B,T,D], and integer IDs [B,C].

    Input dimensions are supplied when constructing the network and saved by the
    caller with the recipe. Outputs [B,O] are unconstrained learned coordinates.
    Missing-value handling and physical output interpretation belong to callers.
    """

    category_offsets: Tensor
    static_indices: Tensor
    categorical_indices: Tensor
    dynamic_indices: Tensor

    def __init__(
        self,
        config: ArchitectureConfig,
        *,
        static_width: int,
        dynamic_channels: int,
        history_steps: int,
        category_sizes: Sequence[int],
        outputs: int,
        static_indices: Sequence[int] | None = None,
        categorical_indices: Sequence[int] | None = None,
        dynamic_indices: Sequence[int] | None = None,
    ):
        super().__init__()
        if min(static_width, dynamic_channels, history_steps, outputs) <= 0:
            raise ValueError("Input and output dimensions must be positive")
        if any(size < 1 for size in category_sizes):
            raise ValueError("Category vocabulary sizes must be positive")
        self.config = config
        self.static_width = static_width
        self.dynamic_channels = dynamic_channels
        self.history_steps = history_steps
        static_indices = (
            list(range(static_width)) if static_indices is None else list(static_indices)
        )
        categorical_indices = (
            list(range(len(category_sizes)))
            if categorical_indices is None
            else list(categorical_indices)
        )
        dynamic_indices = (
            list(range(dynamic_channels)) if dynamic_indices is None else list(dynamic_indices)
        )
        for name, indices in (
            ("static_indices", static_indices),
            ("categorical_indices", categorical_indices),
            ("dynamic_indices", dynamic_indices),
        ):
            self.register_buffer(name, torch.tensor(indices, dtype=torch.long), persistent=False)
        category_sizes = [category_sizes[i] for i in categorical_indices]
        sizes = torch.tensor(category_sizes, dtype=torch.long)
        self.register_buffer("category_offsets", sizes.cumsum(0) - sizes)
        self.embedding = nn.Embedding(sum(category_sizes), config.embedding_dim)
        self.static_encoder = DenseStack(
            len(static_indices) + len(category_sizes) * config.embedding_dim, config.static_encoder
        )
        self.dynamic_encoder = DenseStack(
            history_steps * len(dynamic_indices), config.dynamic_encoder
        )
        self.backbone = DenseStack(
            self.static_encoder.output_width + self.dynamic_encoder.output_width, config.backbone
        )
        if config.target_heads is None:
            self.heads = nn.ModuleList([nn.Linear(self.backbone.output_width, outputs)])
        else:
            heads = []
            for _ in range(outputs):
                hidden = DenseStack(self.backbone.output_width, config.target_heads)
                heads.append(nn.Sequential(hidden, nn.Linear(hidden.output_width, 1)))
            self.heads = nn.ModuleList(heads)

    def forward(self, inputs: ModelInputs) -> Tensor:
        embedded = self.embedding(
            inputs.categorical.index_select(1, self.categorical_indices) + self.category_offsets
        ).flatten(1)
        joined = torch.cat(
            (
                self.static_encoder(
                    torch.cat((inputs.static.index_select(1, self.static_indices), embedded), -1)
                ),
                self.dynamic_encoder(
                    inputs.dynamic.index_select(2, self.dynamic_indices).flatten(1)
                ),
            ),
            -1,
        )
        hidden = self.backbone(joined)
        return torch.cat([head(hidden) for head in self.heads], -1)

    def encode_sequence(self, inputs: ModelInputs, stride: int) -> tuple[Tensor, Tensor]:
        """Share static encoding and predict each trailing dynamic history independently."""
        embedded = self.embedding(
            inputs.categorical.index_select(1, self.categorical_indices) + self.category_offsets
        ).flatten(1)
        static = self.static_encoder(
            torch.cat((inputs.static.index_select(1, self.static_indices), embedded), -1)
        )
        # unfold returns [B,L,D,H]; restore chronological [B,L,H,D] before flattening.
        histories = (
            inputs.dynamic.index_select(2, self.dynamic_indices)
            .unfold(1, self.history_steps, stride)
            .permute(0, 1, 3, 2)
        )
        batch, steps = histories.shape[:2]
        dynamic = self.dynamic_encoder(histories.reshape(batch * steps, -1))
        joined = torch.cat(
            (
                static[:, None, :].expand(-1, steps, -1).reshape(batch * steps, -1),
                dynamic,
            ),
            -1,
        )
        latent = self.backbone(joined)
        coordinates = torch.cat([head(latent) for head in self.heads], -1)
        return latent.reshape(batch, steps, -1), coordinates.reshape(batch, steps, -1)
