import pytest
import torch

from kim_da.graph import GraphDefinition
from kim_da.real_world import (
    ExplicitGraphRegionalAIFS,
    PersistenceBoundaryProvider,
    SequenceBoundaryProvider,
    build_real_aifs,
)
from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.real_world.model import RealRegionalAIFS


def small_case() -> tuple[EastAsiaDomain, RealAtmosphereSpec]:
    domain = EastAsiaDomain(
        lat_min=0.0,
        lat_max=4.0,
        lon_min=0.0,
        lon_max=6.0,
        dlat=1.0,
        dlon=1.0,
    )
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000, 500),
        upper_air_variables=("t", "q"),
        surface_variables=("msl",),
        history=2,
        dt_hours=1,
    )
    return domain, spec


def test_graph_definition_has_explicit_normalized_mappings() -> None:
    graph = GraphDefinition.regional_multiscale((5, 7), mesh_stride=2, mesh_levels=2)

    assert graph.mesh_shape == (3, 4)
    assert graph.grid_to_mesh_edge_index.shape[0] == 2
    assert graph.mesh_edge_attr.shape[1] == 4
    source_weight = torch.zeros(35).index_add(
        0, graph.grid_to_mesh_edge_index[0], graph.grid_to_mesh_edge_attr[:, -1]
    )
    assert torch.allclose(source_weight, torch.ones_like(source_weight))
    assert set(graph.mesh_edge_attr[:, -1].tolist()) == {0.5, 1.0}


def test_explicit_graph_model_forward_rollout_and_gradient() -> None:
    domain, spec = small_case()
    model = ExplicitGraphRegionalAIFS(
        domain,
        spec,
        hidden=8,
        processor_blocks=2,
        mesh_stride=2,
        mesh_levels=2,
        dropout=0.0,
        boundary_blend_width=1,
    )
    history = torch.randn(
        1, spec.history, spec.prognostic_channels, domain.ny, domain.nx, requires_grad=True
    )
    boundaries = torch.randn(1, 2, spec.prognostic_channels, domain.ny, domain.nx)

    prediction = model(history, boundary=boundaries[:, 0])
    rollout = model.differentiable_rollout(
        history,
        2,
        boundary_provider=SequenceBoundaryProvider(boundaries, source="test"),
    )
    prediction.square().mean().backward()

    assert prediction.shape == history[:, -1].shape
    assert rollout.shape == (1, 2, spec.prognostic_channels, domain.ny, domain.nx)
    assert history.grad is not None
    assert torch.isfinite(history.grad).all()
    assert not any("edge_index" in key for key in model.state_dict())


def test_boundary_providers_are_explicit_and_validate_length() -> None:
    history = torch.randn(1, 2, 3, 4, 5)
    persistence = PersistenceBoundaryProvider()
    sequence = SequenceBoundaryProvider(torch.randn(1, 1, 3, 4, 5), source="oracle")

    assert torch.equal(persistence.for_step(8, history), history[:, -1])
    assert sequence.for_step(0, history).shape == history[:, -1].shape
    with pytest.raises(ValueError, match="oracle.*1 step"):
        sequence.for_step(1, history)


def test_factory_preserves_legacy_and_selects_explicit_graph() -> None:
    domain, spec = small_case()
    legacy = build_real_aifs(domain, spec, {"hidden": 8, "processor_blocks": 1})
    explicit = build_real_aifs(
        domain,
        spec,
        {
            "architecture": "explicit_graph_gnn",
            "hidden": 8,
            "processor_blocks": 1,
            "mesh_stride": 2,
            "mesh_levels": 1,
        },
    )

    assert isinstance(legacy, RealRegionalAIFS)
    assert isinstance(explicit, ExplicitGraphRegionalAIFS)
    assert not legacy.load_state_dict(legacy.state_dict()).missing_keys
