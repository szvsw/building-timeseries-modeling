"""The 24 full- and quarter-size hourly surrogate architectures."""

from dataclasses import asdict, dataclass, replace

from building_timeseries_modeling.ml.artifacts import PredictorSpec
from building_timeseries_modeling.ml.autoregressive import AutoregressiveConfig
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import Predictor, seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.physical import MODEL_CHANNELS

REFERENCE_PARAMETERS = 4_455_094
CAMPAIGN_EPOCHS = 300


@dataclass(frozen=True)
class Cell:
    index: int
    history_hours: int
    gru: bool
    encoders_and_heads: bool
    backbone_first_width: int
    parameters: int
    size: str = "full"

    @property
    def name(self) -> str:
        model = "gru" if self.gru else "ff"
        branches = "encoders-heads" if self.encoders_and_heads else "backbone"
        name = f"h{self.history_hours:02d}-{model}-{branches}"
        return name if self.size == "full" else f"{name}-{self.size}"

    @property
    def short_name(self) -> str:
        """Paper label for the architecture, independent of weights and rollout settings."""
        model = "GRU" if self.gru else "FF"
        branches = "EH" if self.encoders_and_heads else "JH"
        size = {"full": "L", "quarter": "S"}[self.size]
        return f"{model}-{branches}-{self.history_hours:02d}-{size}"

    def record(self, *, legacy: bool = False) -> dict:
        """Describe the cell, optionally preserving the original v1 recipe format."""
        fields = asdict(self)
        if self.size == "full":
            del fields["size"]  # Preserve the original release's recipe and dry-run contract.
        if not legacy:
            fields["short_name"] = self.short_name
        return {"name": self.name, **fields}

    def spec(self, layout: StaticLayout) -> PredictorSpec:
        if self.size == "full":
            encoder_widths, backbone_tail, head_widths = (512, 256), (512, 256, 256), (256, 128)
        elif self.size == "quarter":
            encoder_widths, backbone_tail, head_widths = (144, 128), (192, 144, 144), (144, 128)
        else:
            raise ValueError(f"Unknown model size: {self.size}")
        encoder = DenseStackConfig(widths=encoder_widths) if self.encoders_and_heads else None
        return PredictorSpec(
            architecture=ArchitectureConfig(
                static_encoder=encoder,
                dynamic_encoder=encoder,
                backbone=DenseStackConfig(widths=(self.backbone_first_width, *backbone_tail)),
                target_heads=DenseStackConfig(widths=head_widths)
                if self.encoders_and_heads
                else None,
            ),
            history_steps=4 * self.history_hours + 1,
            dynamic_names=MODEL_CHANNELS,
            layout=layout,
            targets=seven_targets(),
            autoregressive=AutoregressiveConfig(hidden_width=128, physical_feedback=False)
            if self.gru
            else None,
        )


# Only the first backbone width is adjusted (multiples of 32). All other layers
# in a family retain their reference widths, including the width of the GRU input.
CELLS = (
    Cell(0, 1, False, False, 2304, 4_468_655),
    Cell(1, 1, False, True, 2528, 4_451_663),
    Cell(2, 1, True, False, 2208, 4_473_270),
    Cell(3, 1, True, True, 2368, 4_469_366),
    Cell(4, 8, False, False, 1600, 4_466_863),
    Cell(5, 8, False, True, 2112, 4_440_175),
    Cell(6, 8, True, False, 1536, 4_478_646),
    Cell(7, 8, True, True, 1952, 4_457_878),
    Cell(8, 24, False, False, 928, 4_401_711),
    Cell(9, 24, False, True, 1216, 4_470_255),
    Cell(10, 24, True, False, 896, 4_439_222),
    Cell(11, 24, True, True, 1024, 4_455_094),
)

# Quarter-size models retain the scenario, temporal support, GRU width and depth
# of each full-size counterpart. W and the exact trainable count are frozen.
QUARTER_CELLS = tuple(
    replace(cell, size="quarter", backbone_first_width=width, parameters=count)
    for cell, (width, count) in zip(
        CELLS,
        (
            (688, 1_111_487),
            (1208, 1_115_255),
            (608, 1_113_926),
            (928, 1_113_654),
            (448, 1_108_543),
            (944, 1_113_119),
            (400, 1_120_902),
            (672, 1_115_126),
            (248, 1_100_831),
            (352, 1_113_391),
            (224, 1_124_806),
            (128, 1_137_046),
        ),
        strict=True,
    )
)
MATRICES = {"full": CELLS, "quarter": QUARTER_CELLS}


def build_cell(cell: Cell, transforms: dict) -> tuple[Predictor, PredictorSpec]:
    if (
        transforms["contract"] != "energy-ai-fitting-transforms-v1"
        or tuple(transforms["dynamic_names"]) != MODEL_CHANNELS
        or transforms["targets"] != seven_targets().model_dump(mode="json")
    ):
        raise ValueError("Incompatible normalization feature/target contract")
    spec = cell.spec(StaticLayout.model_validate(transforms["layout"]))
    model = spec.build()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reference = REFERENCE_PARAMETERS / 4 if cell.size == "quarter" else REFERENCE_PARAMETERS
    if count != cell.parameters or abs(count / reference - 1) > 0.05:
        raise ValueError(f"{cell.name} parameter count is outside the frozen contract: {count}")
    model.inputs.load_state_dict(transforms["inputs"], strict=True)
    model.outputs.load_state_dict(transforms["outputs"], strict=True)
    return model, spec
