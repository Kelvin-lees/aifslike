import torch

from kim_da.real_world.assimilation import (
    RealRadianceBatch,
    real_fourdvar_cost,
    real_fourdvar_optimize,
    real_fourdvar_optimize_result,
    real_observation_cost,
)
from kim_da.real_world.background_error import DiagonalBackgroundErrorTransform
from kim_da.real_world.config import EastAsiaDomain, RealAtmosphereSpec
from kim_da.real_world.explicit_graph_model import ExplicitGraphRegionalAIFS
from kim_da.real_world.model import RealRegionalAIFS
from kim_da.real_world.radiance import PressureLevelRadianceOperator, RealSatelliteChannelSet


def setup_case() -> tuple[
    RealRegionalAIFS,
    PressureLevelRadianceOperator,
    RealSatelliteChannelSet,
    torch.Tensor,
]:
    domain = EastAsiaDomain(lat_min=0, lat_max=2, lon_min=0, lon_max=2, dlat=1, dlon=1)
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000,),
        upper_air_variables=("t",),
        surface_variables=(),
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
        boundary_blend_width=0,
    )
    channel = RealSatelliteChannelSet(
        name="test",
        channels=("1",),
        variable="t",
        peak_levels_hpa=(1000,),
        widths_hpa=(100,),
        error_std=(1.0,),
    )
    operator = PressureLevelRadianceOperator(domain, spec)
    latlon = torch.tensor([[1.0, 1.0]])
    return model, operator, channel, latlon


def test_radiance_operator_denormalizes_state() -> None:
    model, _, channel, latlon = setup_case()
    mean = torch.full((model.spec.prognostic_channels, 1, 1), 280.0)
    std = torch.full_like(mean, 10.0)
    operator = PressureLevelRadianceOperator(model.domain, model.spec, mean, std)
    normalized = torch.zeros(1, model.spec.prognostic_channels, model.domain.ny, model.domain.nx)

    observed = operator.observe_points(normalized, channel, latlon)

    assert torch.allclose(observed, torch.tensor([[[280.0]]]))


def test_observation_cost_is_weighted_by_scalar_observation_count() -> None:
    model, operator, channel, latlon = setup_case()
    states = torch.zeros(1, 1, 1, 3, 3)
    three_points = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    observations = [
        RealRadianceBatch(0, channel, latlon, torch.ones(1, 1, 1), torch.ones(1)),
        RealRadianceBatch(0, channel, three_points, torch.full((1, 1, 3), 2.0), torch.ones(1)),
    ]

    cost = real_observation_cost(states, observations, operator)

    assert torch.allclose(cost, torch.tensor(1.625))


def test_observation_cost_supports_bayesian_sum_reduction() -> None:
    _, operator, channel, latlon = setup_case()
    states = torch.zeros(1, 1, 1, 3, 3)
    observation = RealRadianceBatch(
        0, channel, latlon, torch.full((1, 1, 1), 2.0), torch.ones(1)
    )

    cost = real_observation_cost(states, [observation], operator, reduction="sum")

    assert torch.allclose(cost, torch.tensor(2.0))


def test_autograd_matches_finite_difference() -> None:
    torch.manual_seed(0)
    model, operator, channel, latlon = setup_case()
    model.eval()
    model.requires_grad_(False)
    background = torch.randn(1, 2, 1, 3, 3)
    control = torch.zeros_like(background[:, -1], requires_grad=True)
    observation = RealRadianceBatch(
        time_index=1,
        channel_set=channel,
        latlon=latlon,
        values=torch.zeros(1, 1, 1),
        error_std=torch.ones(1),
    )

    _, costs = real_fourdvar_cost(
        model,
        control,
        background[:, -1],
        background[:, :-1],
        None,
        [observation],
        operator,
        torch.ones(1, 1, 1),
    )
    costs.total.backward()
    autograd_value = float(control.grad[0, 0, 1, 1])
    epsilon = 1e-3
    with torch.no_grad():
        plus = control.detach().clone()
        minus = control.detach().clone()
        plus[0, 0, 1, 1] += epsilon
        minus[0, 0, 1, 1] -= epsilon
        plus_cost = real_fourdvar_cost(
            model, plus, background[:, -1], background[:, :-1], None,
            [observation], operator, torch.ones(1, 1, 1),
        )[1].total
        minus_cost = real_fourdvar_cost(
            model, minus, background[:, -1], background[:, :-1], None,
            [observation], operator, torch.ones(1, 1, 1),
        )[1].total
    finite_difference = float((plus_cost - minus_cost) / (2 * epsilon))

    assert abs(autograd_value - finite_difference) < 2e-3


def test_fourdvar_reduces_cost_and_restores_model_grad_flags() -> None:
    model, operator, channel, latlon = setup_case()
    model.train()
    background = torch.zeros(1, 2, 1, 3, 3)
    background[:, -1, 0, 1, 1] = 2.0
    observation = RealRadianceBatch(
        time_index=0,
        channel_set=channel,
        latlon=latlon,
        values=torch.zeros(1, 1, 1),
        error_std=torch.ones(1),
    )

    analysis, costs = real_fourdvar_optimize(
        model,
        background,
        boundaries=None,
        observations=[observation],
        radiance_operator=operator,
        background_std=torch.full((1, 1, 1), 10.0),
        outer_steps=10,
        lr=0.5,
    )

    assert costs[-1] < costs[0]
    assert abs(float(analysis[0, 0, 1, 1])) < abs(float(background[0, -1, 0, 1, 1]))
    assert model.training
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_initial_time_only_and_empty_observations_are_supported() -> None:
    model, operator, channel, latlon = setup_case()
    background = torch.zeros(1, 2, 1, 3, 3)
    initial = RealRadianceBatch(0, channel, latlon, torch.zeros(1, 1, 1), torch.ones(1))

    analysis, initial_costs = real_fourdvar_optimize(
        model, background, None, [initial], operator, torch.ones(1, 1, 1), outer_steps=1
    )
    empty_analysis, empty_costs = real_fourdvar_optimize(
        model, background, None, [], operator, torch.ones(1, 1, 1), outer_steps=1
    )

    assert analysis.shape == background[:, -1].shape
    assert initial_costs[-1] == 0.0
    assert torch.equal(empty_analysis, background[:, -1])
    assert empty_costs == [0.0, 0.0]


def test_explicit_graph_fourdvar_backpropagates_future_observation() -> None:
    torch.manual_seed(4)
    domain = EastAsiaDomain(lat_min=0, lat_max=4, lon_min=0, lon_max=4, dlat=1, dlon=1)
    spec = RealAtmosphereSpec(
        pressure_levels_hpa=(1000,),
        upper_air_variables=("t",),
        surface_variables=(),
        history=2,
        dt_hours=1,
    )
    model = ExplicitGraphRegionalAIFS(
        domain,
        spec,
        hidden=8,
        processor_blocks=1,
        mesh_stride=2,
        mesh_levels=1,
        dropout=0.0,
        boundary_blend_width=0,
    )
    operator = PressureLevelRadianceOperator(domain, spec)
    channel = RealSatelliteChannelSet(
        name="test",
        channels=("1",),
        variable="t",
        peak_levels_hpa=(1000,),
        widths_hpa=(100,),
        error_std=(1.0,),
    )
    background = torch.randn(1, 2, 1, 5, 5)
    latlon = torch.tensor([[2.0, 2.0]])
    observation = RealRadianceBatch(
        time_index=1,
        channel_set=channel,
        latlon=latlon,
        values=torch.zeros(1, 1, 1),
        error_std=torch.ones(1),
    )

    analysis, costs = real_fourdvar_optimize(
        model,
        background,
        boundaries=None,
        observations=[observation],
        radiance_operator=operator,
        background_std=torch.ones(1, 1, 1),
        outer_steps=2,
        lr=0.5,
        cost_reduction="sum",
    )

    assert analysis.shape == background[:, -1].shape
    assert costs[-1] < costs[0]
    assert all(torch.isfinite(torch.tensor(costs)))


def test_fourdvar_accepts_preconditioned_background_transform() -> None:
    model, operator, channel, latlon = setup_case()
    background = torch.zeros(1, 2, 1, 3, 3)
    background[:, -1, 0, 1, 1] = 2.0
    observation = RealRadianceBatch(
        time_index=0,
        channel_set=channel,
        latlon=latlon,
        values=torch.zeros(1, 1, 1),
        error_std=torch.ones(1),
    )
    transform = DiagonalBackgroundErrorTransform(torch.tensor([10.0]))

    result = real_fourdvar_optimize_result(
        model,
        background,
        boundaries=None,
        observations=[observation],
        radiance_operator=operator,
        background_std=torch.ones(1, 1, 1),
        outer_steps=5,
        lr=0.5,
        cost_reduction="sum",
        background_transform=transform,
    )

    assert result.costs[-1] < result.costs[0]
    assert abs(float(result.analysis[0, 0, 1, 1])) < 2.0
    assert torch.count_nonzero(result.control) > 0
