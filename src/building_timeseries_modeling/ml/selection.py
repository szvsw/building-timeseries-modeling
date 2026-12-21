"""Named neural-input ablations; physical preparation retains its complete inputs."""

from pydantic import BaseModel, ConfigDict


class FeatureSelection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    exclude_static: tuple[str, ...] = ()
    exclude_categorical: tuple[str, ...] = ()
    exclude_dynamic: tuple[str, ...] = ()

    def indices(self, names: tuple[str, ...], excluded: tuple[str, ...]) -> list[int]:
        """Exact names only: reject typos and duplicate exclusions at construction."""
        if len(set(excluded)) != len(excluded) or set(excluded) - set(names):
            raise ValueError(f"Unknown or duplicate feature exclusions: {excluded}")
        return [i for i, name in enumerate(names) if name not in excluded]
