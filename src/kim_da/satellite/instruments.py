from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentPreprocessingConfig:
    """Conservative first-pass channel set; tune with monitoring statistics."""

    name: str
    initial_channels: tuple[int, ...]
    error_std_k: tuple[float, ...]
    notes: str


ATOVS_INSTRUMENTS = {
    "amsua": InstrumentPreprocessingConfig(
        name="amsua",
        initial_channels=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
        error_std_k=(0.35, 0.35, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 0.9),
        notes="Temperature-sounding baseline; channel use still requires platform-specific monitoring.",
    ),
    "mhs": InstrumentPreprocessingConfig(
        name="mhs",
        initial_channels=(3, 4, 5),
        error_std_k=(1.2, 1.4, 1.6),
        notes="Humidity-sounding baseline; precipitation/cloud screening is required.",
    ),
}
