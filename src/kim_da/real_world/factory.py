from __future__ import annotations

from typing import Any, Union

from .config import EastAsiaDomain, RealAtmosphereSpec
from .explicit_graph_model import ExplicitGraphRegionalAIFS
from .model import RealRegionalAIFS


EXPLICIT_GRAPH_ARCHITECTURE = "explicit_graph_gnn"
LEGACY_GRAPH_ARCHITECTURES = {"grid_mesh_aifs", "legacy_grid_mesh_gnn"}
RealAIFSModel = Union[RealRegionalAIFS, ExplicitGraphRegionalAIFS]


def build_real_aifs(
    domain: EastAsiaDomain,
    spec: RealAtmosphereSpec,
    model_config: dict[str, Any] | None = None,
    **overrides: Any,
) -> RealAIFSModel:
    """Build a model while preserving checkpoints created before architecture tags."""

    config = dict(model_config or {})
    config.update(overrides)
    architecture = config.pop("architecture", "legacy_grid_mesh_gnn")
    if architecture == EXPLICIT_GRAPH_ARCHITECTURE:
        return ExplicitGraphRegionalAIFS(domain, spec, **config)
    if architecture in LEGACY_GRAPH_ARCHITECTURES:
        return RealRegionalAIFS(domain, spec, **config)
    raise ValueError(
        f"Unknown architecture '{architecture}'. Expected '{EXPLICIT_GRAPH_ARCHITECTURE}' "
        f"or one of {sorted(LEGACY_GRAPH_ARCHITECTURES)}."
    )
