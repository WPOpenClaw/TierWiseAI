"""Routing profiles: per-layer expert selection counts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tierwiseai.io_util import dump_json, load_json

SCHEMA = "tierwiseai.profile.v1"


@dataclass
class Profile:
    name: str
    source: str
    layers: dict[int, list[float]]
    notes: list[str] = field(default_factory=list)
    estimate: bool = False

    def counts(self, layer: int) -> list[float] | None:
        return self.layers.get(layer)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "source": self.source,
            "estimate": self.estimate,
            "notes": list(self.notes),
            "layers": {str(i): [float(c) for c in counts] for i, counts in sorted(self.layers.items())},
        }


def save_profile(path: str | Path, profile: Profile) -> None:
    dump_json(path, profile.to_dict())


def load_profile(path: str | Path) -> Profile:
    data = load_json(path)
    layers = {int(k): [float(c) for c in v] for k, v in data.get("layers", {}).items()}
    return Profile(
        name=data.get("name") or Path(path).stem,
        source=data.get("source") or "file",
        layers=layers,
        notes=list(data.get("notes") or []),
        estimate=bool(data.get("estimate")),
    )


def mock_profile(n_expert: int = 32, n_layer: int = 8) -> Profile:
    """Two skewed layers and six uniform layers with increasing traffic.

    This is a fixture so ``tierwise run --mock`` can show both placement
    decisions. It is not a routing measurement.
    """
    layers: dict[int, list[float]] = {}
    for index in (0, 1):
        counts = [1.0] * n_expert
        counts[0] = 1000.0
        layers[index] = counts
    for offset, hits in enumerate((100, 200, 300, 400, 500, 600)):
        share = hits / n_expert
        layers[2 + offset] = [share] * n_expert
    return Profile(
        name="mock-mixed",
        source="synthetic",
        layers=layers,
        estimate=True,
        notes=[
            "Synthetic routing fixture. Layers 0 and 1 are skewed. "
            "Layers 2-7 are uniform, with rising total hits. Not a measurement."
        ],
    )


def empty_profile(name: str = "none") -> Profile:
    return Profile(
        name=name,
        source="none",
        layers={},
        estimate=True,
        notes=[
            "No routing profile was supplied. Every expert layer is treated as "
            "unknown and is eligible for whole-tensor VRAM placement. The skew "
            "rule cannot fire without counts."
        ],
    )
