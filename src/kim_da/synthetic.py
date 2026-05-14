import torch
from torch.nn import functional as F


def make_initial_state(batch: int, variables: int, ny: int, nx: int, device: str = "cpu") -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, ny, device=device)
    x = torch.linspace(-1.0, 1.0, nx, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    states = []
    for v in range(variables):
        wave = torch.sin((v + 1) * torch.pi * xx) * torch.cos((v + 2) * torch.pi * yy / 2)
        blob = torch.exp(-((xx - 0.25) ** 2 + (yy + 0.2) ** 2) / (0.12 + 0.02 * v))
        states.append(wave + blob)
    state = torch.stack(states, dim=0).unsqueeze(0).repeat(batch, 1, 1, 1)
    return state + 0.05 * torch.randn_like(state)


def toy_dynamics_step(state: torch.Tensor) -> torch.Tensor:
    lap = (
        torch.roll(state, 1, dims=-1)
        + torch.roll(state, -1, dims=-1)
        + torch.roll(state, 1, dims=-2)
        + torch.roll(state, -1, dims=-2)
        - 4.0 * state
    )
    adv = 0.04 * (torch.roll(state, 1, dims=-1) - torch.roll(state, -1, dims=-2))
    cross = 0.02 * torch.tanh(state.mean(dim=1, keepdim=True))
    nxt = state + 0.08 * lap + adv + cross
    return F.avg_pool2d(nxt, kernel_size=3, stride=1, padding=1)


def make_sequence(batch: int, variables: int, ny: int, nx: int, length: int, device: str = "cpu") -> torch.Tensor:
    state = make_initial_state(batch, variables, ny, nx, device=device)
    seq = [state]
    for _ in range(length - 1):
        state = toy_dynamics_step(state)
        seq.append(state)
    return torch.stack(seq, dim=1)

