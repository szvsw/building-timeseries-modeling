"""ResStock source interpretation and resident physical feature expansion."""

from .encoding import CategorySpec, CompiledStatic, StaticLayout
from .expansion import ACTIVITY_NAMES, Activities, FeatureBatch, normalize_annual_activity
from .loading import LoadedWindows, WindowConfig, assemble_windows, read_windows
from .physical import FUELS, MODEL_CHANNELS, PHYSICAL_CHANNELS, WEATHER_CHANNELS, ModelFeatures
from .publication import PublishedMetadata, SelectedRows
from .resident import AdmissionReport, ResidentFeatures, SlidingBatch
from .rules import END_USES, GAIN_COMPONENTS, RULE_VERSION
from .static import StaticBatch, StaticFeatures, static_schema
from .weather import monthly_mean_temperature, weather_at_quarters

__all__ = [
    "ACTIVITY_NAMES",
    "END_USES",
    "FUELS",
    "GAIN_COMPONENTS",
    "MODEL_CHANNELS",
    "PHYSICAL_CHANNELS",
    "RULE_VERSION",
    "WEATHER_CHANNELS",
    "Activities",
    "AdmissionReport",
    "CategorySpec",
    "CompiledStatic",
    "FeatureBatch",
    "LoadedWindows",
    "ModelFeatures",
    "PublishedMetadata",
    "ResidentFeatures",
    "SelectedRows",
    "SlidingBatch",
    "StaticBatch",
    "StaticFeatures",
    "StaticLayout",
    "WindowConfig",
    "assemble_windows",
    "monthly_mean_temperature",
    "normalize_annual_activity",
    "read_windows",
    "static_schema",
    "weather_at_quarters",
]
