"""Boundary points for replacing the local prototype with Anemoi components.

This module intentionally avoids importing Anemoi at module import time. Install
the optional `anemoi` extra and use these names as the migration checklist.
"""


ANEMOI_PACKAGES = {
    "datasets": "Build training-ready regional analysis/forecast datasets.",
    "graphs": "Create limited-area or stretched-grid graph topology.",
    "models": "Move RegionalAIFS blocks into an Anemoi model component.",
    "training": "Replace the local training loop with Hydra/Lightning recipes.",
    "inference": "Run cycling forecasts from trained checkpoints.",
}


def print_migration_targets() -> None:
    for name, purpose in ANEMOI_PACKAGES.items():
        print(f"anemoi-{name}: {purpose}")

