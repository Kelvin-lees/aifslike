import torch

from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.real_world.model import RealRegionalAIFS


def small_model() -> tuple[RealRegionalAIFS, RealAtmosphereSpec]:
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
    model = RealRegionalAIFS(
        domain,
        spec,
        hidden=8,
        processor_blocks=2,
        mesh_stride=2,
        mesh_levels=2,
        dropout=0.0,
        boundary_blend_width=1,
    )
    return model, spec


def test_grid_mesh_aifs_forward_and_gradient() -> None:
    model, spec = small_model()
    history = torch.randn(1, spec.history, spec.prognostic_channels, 5, 7, requires_grad=True)
    prediction = model(history)

    assert prediction.shape == (1, spec.prognostic_channels, 5, 7)
    prediction.square().mean().backward()
    assert history.grad is not None
    assert torch.isfinite(history.grad).all()


def test_differentiable_rollout_supports_zero_steps() -> None:
    model, spec = small_model()
    history = torch.randn(1, spec.history, spec.prognostic_channels, 5, 7)

    rollout = model.differentiable_rollout(history, 2)
    empty = model.differentiable_rollout(history, 0)

    assert rollout.shape == (1, 2, spec.prognostic_channels, 5, 7)
    assert empty.shape == (1, 0, spec.prognostic_channels, 5, 7)


def test_land_sst_is_zero_in_prediction() -> None:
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
        upper_air_variables=("t",),
        surface_variables=("sst",),
        history=2,
        dt_hours=1,
    )
    model = RealRegionalAIFS(
        domain,
        spec,
        hidden=8,
        processor_blocks=1,
        mesh_stride=2,
        mesh_levels=1,
        dropout=0.0,
        boundary_blend_width=1,
    )
    static = torch.zeros(2, domain.ny, domain.nx)
    static[0, 0, 0] = 1.0
    model.set_static_fields(static)
    history = torch.randn(1, spec.history, spec.prognostic_channels, domain.ny, domain.nx)

    prediction = model(history)
    sst_idx = spec.upper_air_channels

    assert prediction[0, sst_idx, 0, 0] == 0
