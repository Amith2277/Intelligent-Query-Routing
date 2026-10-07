"""Incident-drift workload scheduler (spec v3, Section 8.3).

Phases change BOTH the shape mix and the query parameters, and are measured in
query counts (simulated time), never wall-clock seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rqr.querygen import SHAPES


@dataclass(frozen=True)
class Phase:
    name: str
    n_queries: int
    class_mass: dict          # {"point": p, "scan": 1 - p}
    end_age_mean_h: float     # how recent the windows are
    max_width_s: float        # how wide they can get
    hot_hosts_share: float    # share of host filters drawn from the "incident" hosts


STEADY = dict(class_mass={"point": 0.85, "scan": 0.15}, end_age_mean_h=24.0,
              max_width_s=7 * 86400, hot_hosts_share=0.0)
BURST = dict(class_mass={"point": 0.20, "scan": 0.80}, end_age_mean_h=0.5,
             max_width_s=12 * 3600, hot_hosts_share=0.8)
RECOVERY = dict(class_mass={"point": 0.70, "scan": 0.30}, end_age_mean_h=6.0,
                max_width_s=2 * 86400, hot_hosts_share=0.3)

DEFAULT_TIMELINE = [
    Phase("steady", 3000, **STEADY),
    Phase("incident_burst", 1500, **BURST),
    Phase("recovery", 1500, **RECOVERY),
    Phase("steady_after", 2000, **STEADY),
]


def shape_probabilities(class_mass: dict) -> tuple[list[str], np.ndarray]:
    """Mass per CLASS, split evenly inside each class (fixes v2's skew)."""
    names = list(SHAPES)
    per_class = {c: sum(1 for s in names if SHAPES[s] == c) for c in class_mass}
    p = np.array([class_mass[SHAPES[s]] / per_class[SHAPES[s]] for s in names])
    return names, p / p.sum()


def stream(timeline=DEFAULT_TIMELINE, seed=42):
    """Yields (position, phase_name, shape_id, phase_params). The caller turns each
    into a concrete query by sampling from the labeled pool for that phase."""
    rng = np.random.default_rng(seed)
    pos = 0
    for ph in timeline:
        names, p = shape_probabilities(ph.class_mass)
        for idx in rng.choice(len(names), size=ph.n_queries, p=p):
            yield pos, ph.name, names[int(idx)], ph
            pos += 1
