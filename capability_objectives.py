"""Capability-objective utilities for the 16-profile cyber topologies.

An objective is any nonempty subset of the four binary profile features.
For example, ("edr",) asks a yes/no question; ("edr", "cleanup") has four
labels; all four features retain all 16 configurations as distinct labels.
"""
from __future__ import annotations

from methods import relabel

CAPABILITIES = ("edr", "ids", "decoy", "cleanup")

# Edit this list in a runner, or pass --capability repeatedly at the command
# line. Names are only labels for output files; the selected tuple controls phi.
OBJECTIVE_PRESETS = {
    "edr": ("edr",),
    "ids": ("ids",),
    "decoy": ("decoy",),
    "cleanup": ("cleanup",),
    "edr+ids": ("edr", "ids"),
    "edr+decoy": ("edr", "decoy"),
    "edr+cleanup": ("edr", "cleanup"),
    "ids+decoy": ("ids", "decoy"),
    "ids+cleanup": ("ids", "cleanup"),
    "cleanup+decoy": ("cleanup", "decoy"),
    "edr+ids+decoy": ("edr", "ids", "decoy"),
    "edr+ids+cleanup": ("edr", "ids", "cleanup"),
    "edr+decoy+cleanup": ("edr", "decoy", "cleanup"),
    "ids+decoy+cleanup": ("ids", "decoy", "cleanup"),
    "all": CAPABILITIES,
}


def normalize_capabilities(capabilities):
    selected = tuple(capabilities)
    if not selected:
        raise ValueError("Select at least one capability.")
    unknown = set(selected).difference(CAPABILITIES)
    if unknown:
        raise ValueError(f"Unknown capabilities: {sorted(unknown)}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate capability selection: {selected}")
    return selected


def capability_label(features, capabilities):
    return "|".join(f"{name}={int(features[name])}" for name in capabilities)


def objective_label_map(aut, capabilities):
    """Map every profile to the joint label of the selected capabilities."""
    selected = normalize_capabilities(capabilities)
    if not hasattr(aut, "profile_features"):
        raise ValueError(
            "This topology has no profile_features metadata; use a builder from "
            "PAPER_TOPOLOGIES or attach {theta: feature_dict} first."
        )
    return {
        theta: capability_label(aut.profile_features[theta], selected)
        for theta in aut.thetas
    }


def make_objective_automaton(aut, capabilities):
    """Return an automaton relabeled for the selected capability objective."""
    return relabel(aut, objective_label_map(aut, capabilities))
