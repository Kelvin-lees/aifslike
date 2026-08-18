from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


class BoundaryProvider(Protocol):
    """Provide the lateral boundary state for one forecast step."""

    def for_step(self, step: int, history: torch.Tensor) -> torch.Tensor:
        ...


@dataclass(frozen=True)
class PersistenceBoundaryProvider:
    """Use the most recent predicted state as the next lateral boundary."""

    def for_step(self, step: int, history: torch.Tensor) -> torch.Tensor:
        del step
        return history[:, -1]


@dataclass(frozen=True)
class SequenceBoundaryProvider:
    """Use an explicit sequence such as global-model or oracle boundary forcing."""

    boundaries: torch.Tensor
    source: str = "external"

    def for_step(self, step: int, history: torch.Tensor) -> torch.Tensor:
        if self.boundaries.ndim != 5:
            raise ValueError("boundaries must have shape [batch, steps, channels, ny, nx].")
        if step >= self.boundaries.shape[1]:
            raise ValueError(
                f"Boundary source '{self.source}' has {self.boundaries.shape[1]} step(s), "
                f"but step {step} was requested."
            )
        boundary = self.boundaries[:, step]
        if boundary.shape != history[:, -1].shape:
            raise ValueError(
                f"Boundary source '{self.source}' returned {tuple(boundary.shape)}; "
                f"expected {tuple(history[:, -1].shape)}."
            )
        return boundary


def resolve_boundary_provider(
    boundaries: torch.Tensor | None,
    provider: BoundaryProvider | None,
) -> BoundaryProvider:
    if boundaries is not None and provider is not None:
        raise ValueError("Pass either boundaries or boundary_provider, not both.")
    if provider is not None:
        return provider
    if boundaries is not None:
        return SequenceBoundaryProvider(boundaries)
    return PersistenceBoundaryProvider()
