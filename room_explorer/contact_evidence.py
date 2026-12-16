"""Classify depth evidence for a proposed contact patch, without inferring a graph."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class PatchEvidence(NamedTuple):
    state: str
    gap_fraction: float
    contact_fraction: float
    unknown_fraction: float


def classify_patch(residual_m, clean, *, tolerance_m=.015, min_view_groups=2,
                   min_gap_fraction=.75, min_contact_fraction=.25):
    """Summarize one equally weighted patch sampled across separated view groups.

    Rows are distinct camera groups (one observation per group per sample); columns
    are proposed contact samples. Residual is depth return minus sample depth, in
    metres. Positive residual beyond the tolerance witnesses free space. Missing,
    occluded, edge-contaminated, and conflicting observations do not decide a site.
    Threshold defaults are prototype values, not calibrated operating points.
    """
    residual_m = np.asarray(residual_m, dtype=float)
    clean = np.asarray(clean, dtype=bool)
    if residual_m.ndim != 2 or clean.shape != residual_m.shape or not all(residual_m.shape):
        raise ValueError('Expected matching nonempty (view groups, samples) arrays')
    if (not np.isfinite(tolerance_m) or tolerance_m <= 0 or min_view_groups < 1
            or not 0 < min_gap_fraction <= 1 or not 0 < min_contact_fraction <= 1):
        raise ValueError('Invalid tolerance or coverage threshold')
    valid = clean & np.isfinite(residual_m)
    gap_votes = (valid & (residual_m > tolerance_m)).sum(axis=0)
    hit_votes = (valid & (np.abs(residual_m) <= tolerance_m)).sum(axis=0)
    gap = (gap_votes >= min_view_groups) & (hit_votes == 0)
    hit = (hit_votes >= min_view_groups) & (gap_votes == 0)
    gap_fraction = float(gap.mean())
    contact_fraction = float(hit.mean())
    unknown_fraction = float((~(gap | hit)).mean())
    if gap_fraction >= min_gap_fraction and not hit.any():
        state = 'gap'
    elif contact_fraction >= min_contact_fraction and gap_fraction < min_gap_fraction:
        state = 'contact'
    else:
        state = 'unknown'
    return PatchEvidence(state, gap_fraction, contact_fraction, unknown_fraction)
