"""Serializable architecture specifications; independent of datasets and training."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Width = Annotated[int, Field(strict=True, gt=0)]


class DenseStackConfig(BaseModel):
    """Width stages with explicit branch depth and shortcut policy.

    Single-linear blocks use Linear → LayerNorm → SiLU → dropout. Two-linear
    blocks use LayerNorm → Linear → SiLU → dropout → Linear → dropout,
    followed by a final stack LayerNorm when normalization is enabled.
    Each width adds one block; both linears in a two-linear block output that width.
    Identity residuals apply only at equal widths;
    projected residuals also learn a skip projection when dimensions change.
    Encoders operate on flattened histories, not recurrent/attention sequences.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    widths: tuple[Width, ...] = ()
    block: Literal["single_linear", "two_linear"] = "single_linear"
    dropout: float = Field(default=0.0, ge=0, lt=1, allow_inf_nan=False)
    residual: Literal["identity", "projected", "none"] = "identity"
    layer_norm: bool = True


class ArchitectureConfig(BaseModel):
    """Optional static/dynamic encoders, shared backbone, optional target heads.

    Category embeddings join static numerical inputs before the static encoder.
    Omitted encoders pass through their inputs. Omitted heads use one linear
    output projection; a head config creates an independent MLP for each output.
    No target scaling, physical reconstruction, or sampling policy lives here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_dim: Width = 8
    static_encoder: DenseStackConfig | None = None
    dynamic_encoder: DenseStackConfig | None = None
    backbone: DenseStackConfig = DenseStackConfig(widths=(2048, 1024, 512, 256, 256, 256))
    target_heads: DenseStackConfig | None = None
