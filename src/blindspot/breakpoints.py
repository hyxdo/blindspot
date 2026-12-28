"""Find how far each setting can move before a model's prediction fails.

A fixed grid only says which of its settings failed. This search walks every
setting away from normal in both directions, stops at the first failure, then
bisects to find the smallest change that causes it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .cases import is_failure
from .model import Classifier, Prediction
from .perturb import AXES, Perturbation, apply


@dataclass(frozen=True)
class Direction:
    """One way a setting can move: from its normal value toward a limit."""

    axis: str
    limit: float

    def value(self, severity: float) -> float:
        """The setting at `severity`, from 0 (normal) to 1 (limit), on the axis's step."""
        start = getattr(Perturbation(), self.axis)
        step = AXES[self.axis].step
        return round(round((start + severity * (self.limit - start)) / step) * step, 6)

    def at(self, severity: float) -> Perturbation:
        return replace(Perturbation(), **{self.axis: self.value(severity)})


def all_directions() -> list[Direction]:
    directions = []
    for axis, (low, high, _) in AXES.items():
        if axis == "motion_angle":  # only meaningful alongside motion blur
            continue
        start = getattr(Perturbation(), axis)
        directions += [Direction(axis, limit) for limit in (low, high) if limit != start]
    return directions


@dataclass(frozen=True)
class BreakPoint:
    direction: Direction
    severity: float | None  # None if the model held all the way to the limit
    perturbation: Perturbation | None
    top: list[Prediction] | None

    @property
    def broke(self) -> bool:
        return self.severity is not None


@dataclass(frozen=True)
class BreakpointResult:
    clean: list[Prediction]
    points: list[BreakPoint]  # most fragile first
    already_wrong: bool = False

    @property
    def broken(self) -> list[BreakPoint]:
        return [point for point in self.points if point.broke]


def find_breakpoints(
    image: np.ndarray,
    classifier: Classifier,
    true_label: str | None = None,
    steps: int = 6,
    refinements: int = 4,
) -> BreakpointResult:
    """Search every direction for the smallest change that makes the model fail."""
    clean = classifier.predict([image])[0]
    if is_failure(clean, clean, true_label):
        return BreakpointResult(clean, [], already_wrong=True)

    # Rounding to the slider step can revisit a setting during bisection.
    cache = {Perturbation(): clean}

    def run(settings: Sequence[Perturbation]) -> list[tuple[list[Prediction], bool]]:
        missing = list(dict.fromkeys(p for p in settings if p not in cache))
        if missing:
            tops = classifier.predict(apply(image, p) for p in missing)
            cache.update(zip(missing, tops, strict=True))
        return [(cache[p], is_failure(clean, cache[p], true_label)) for p in settings]

    directions = all_directions()
    # Advance together, dropping each direction as soon as it fails.
    spans: list[list | None] = [None] * len(directions)
    active = list(range(len(directions)))
    for step in range(1, steps + 1):
        severity = step / steps
        results = run([directions[i].at(severity) for i in active])
        for i, (top, failed) in zip(active, results):
            if failed:
                spans[i] = [(step - 1) / steps, severity, top]
        active = [i for i in active if spans[i] is None]
        if not active:
            break

    for _ in range(refinements):
        active = [index for index, span in enumerate(spans) if span is not None]
        if not active:
            break
        middles = [(spans[i][0] + spans[i][1]) / 2 for i in active]
        results = run([directions[i].at(m) for i, m in zip(active, middles)])
        for i, middle, (top, failed) in zip(active, middles, results):
            if failed:
                spans[i][1:] = [middle, top]
            else:
                spans[i][0] = middle

    points = [
        BreakPoint(d, None, None, None)
        if span is None
        else BreakPoint(d, span[1], d.at(span[1]), span[2])
        for d, span in zip(directions, spans)
    ]
    points.sort(key=lambda p: (p.severity is None, p.severity or 0.0))
    return BreakpointResult(clean, points)
