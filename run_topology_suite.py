"""Repeat the paper experiments on selected 16-profile graph topologies.

The original run_kcdeep.py remains the paper's KC-deep runner.  This separate
driver uses the same certified rule, policies, metrics, and episode code, but
adds a topology key to every output row.

Quick use:
    python run_topology_suite.py A --topology KC-safe-risky
    python run_topology_suite.py all --topology KC-deep --topology KC-foreclose

For a persistent default set, edit ACTIVE_TOPOLOGIES below.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from baselines import build_baselines, make_rho_pomcp
from capability_objectives import (CAPABILITIES, OBJECTIVE_PRESETS,
                                    make_objective_automaton)
from cyber_automaton import PAPER_TOPOLOGIES
from methods import (STOP_RULES, make_policy_plan, policy_greedy, policy_random,
                     softmax)
from run_kcdeep import (DELTA, N_DEFAULT, N_SLOW, SEED, TMAX,
                        episode, run_cell)

BASE = Path(__file__).resolve().parent
OUT = BASE / "results_topology_suite.csv"
OUT_D = BASE / "results_topology_suite_stopping_v3.csv"
OUT_D_PER_CONFIG = BASE / "results_topology_suite_stopping_per_config_v3.csv"

# Comment/uncomment topology names to set the default experiment suite.
# Command-line --topology arguments override this list.
ACTIVE_TOPOLOGIES = [
    "KC-deep",
    "KC-short",
    "KC-long",
    "KC-foreclose",
    "KC-safe-risky",
    "KC-safe-risky-return",
]

# Default objectives for Experiment B. Uncomment or add preset names from
# capability_objectives.py. A --capability selection overrides this list.
ACTIVE_OBJECTIVES = [
    # "decoy",
    # "cleanup",
    # "cleanup+decoy",
    "ids+cleanup",
    "edr",
    "ids",
    "edr+cleanup",
    "all",
]

FIELDS = [
    "topology", "experiment", "objective", "method", "H", "coverage",
    "cov_ci", "correct_given", "accuracy", "acc_ci", "mean_tau", "tau_sd",
    "n_per_cfg", "n_decl", "total",
]

D_DELTAS = [0.8, 0.5, 0.2, 0.1, 0.05, 0.01, 0.001]
D_N_PER_CONFIG = 100
D_FIELDS = [
    "topology", "objective", "delta", "stopping_rule", "n_per_config", "total",
    "n_declared", "n_correct", "n_wrong", "n_stalled", "coverage",
    "wrong_over_KN", "stall_rate", "correct_given_declaration",
    "mean_stopping_time", "stopping_time_sd", "worst_theta",
    "worst_wrong_count", "worst_wrong_over_N",
]

D_PER_CONFIG_FIELDS = [
    "topology", "objective", "delta", "stopping_rule", "theta", "true_label",
    "n_episodes", "n_declared", "n_correct", "n_wrong", "n_stalled",
    "coverage", "wrong_over_N", "stall_rate", "mean_stopping_time",
    "stopping_time_sd",
]


def append_row(row):
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def existing_keys():
    if not OUT.exists():
        return set()
    with open(OUT, newline="") as f:
        return {
            (r["topology"], r["experiment"], r["objective"], r["method"], r["H"])
            for r in csv.DictReader(f)
        }


def require_scipy():
    """Track-and-Stop solves a small LP through SciPy's HiGHS interface."""
    try:
        from scipy.optimize import linprog  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "The topology suite includes Track-and-Stop, which requires SciPy.\n"
            "Install it in the same VS Code interpreter with:\n"
            "  python -m pip install scipy\n"
            "Then rerun the command; cached completed methods will be skipped."
        ) from exc


def save_cell(topology, experiment, objective, method, horizon, aut, policy,
              n_per_cfg, cache):
    key = (topology, experiment, objective, method, str(horizon))
    if key in cache:
        print(f"  {method:16} [cached]")
        return
    rng = np.random.default_rng(SEED)
    started = time.time()
    result = run_cell(aut, policy, n_per_cfg, rng)
    append_row(dict(topology=topology, experiment=experiment,
                    objective=objective, method=method, H=horizon, **result))
    cache.add(key)
    print(f"  {method:16} cov={result['coverage']:.3f} "
          f"acc={result['accuracy']:.3f} tau={result['mean_tau']:.1f} "
          f"({time.time() - started:.0f}s)")


def headline_methods():
    ext = build_baselines()
    return [
        ("CERT-plan", make_policy_plan(H=2, delta=DELTA), 2, N_SLOW),
        ("greedy", policy_greedy, 0, N_DEFAULT),
        ("random", policy_random, 0, N_DEFAULT),
        ("ALINE", ext["ALINE"], 0, N_DEFAULT),
        ("SMC2", ext["SMC2"], 0, N_DEFAULT),
        ("BayesAFD", ext["BayesAFD"], 0, N_DEFAULT),
        ("TrackAndStop", ext["TrackAndStop"], 0, N_DEFAULT),
        ("StickyTaS", ext["StickyTaS"], 0, N_DEFAULT),
        ("rhoPOMCP", make_rho_pomcp(n_sim=24, depth=5), 0, N_SLOW),
    ]


def objective_id(name, capabilities):
    canonical = tuple(c for c in CAPABILITIES if c in capabilities)
    return f"{name}[caps={'+'.join(canonical)}]", canonical


def run_A(topology, aut, cache, objective_specs):
    print(f"\n[{topology}] A: headline comparison by capability objective")
    for objective, capabilities in objective_specs.items():
        selected_id, canonical = objective_id(objective, capabilities)
        objective_aut = make_objective_automaton(aut, canonical)
        print(f"  objective={selected_id}")
        for name, policy, horizon, n in headline_methods():
            save_cell(topology, "A", selected_id, name, horizon, objective_aut,
                      policy, n, cache)


def run_B(topology, aut, cache, objective_specs):
    print(f"\n[{topology}] B: objective-directed probing")
    for objective, capabilities in objective_specs.items():
        # The capability signature is part of the persistent cache key.  Thus
        # changing the subset behind a display name never reuses stale results.
        selected_id, canonical = objective_id(objective, capabilities)
        objective_aut = make_objective_automaton(aut, canonical)
        print(f"  objective={selected_id}")
        ext = build_baselines()
        methods = [
            ("CERT-plan", make_policy_plan(H=2, delta=DELTA), 2, N_DEFAULT),
            ("ALINE", ext["ALINE"], 0, N_DEFAULT),
            ("SMC2", ext["SMC2"], 0, N_DEFAULT),
            ("BayesAFD", ext["BayesAFD"], 0, N_DEFAULT),
            ("TrackAndStop", ext["TrackAndStop"], 0, N_DEFAULT),
            ("rhoPOMCP", ext["rhoPOMCP"], 0, N_DEFAULT),
            ("StickyTaS", ext["StickyTaS"], 0, N_DEFAULT),
            ("random", policy_random, 0, N_DEFAULT),
        ]
        for name, policy, horizon, n in methods:
            save_cell(topology, "B", selected_id, name, horizon, objective_aut,
                      policy, n, cache)


def run_C(topology, aut, cache, objective_specs):
    print(f"\n[{topology}] C: receding-horizon ablation")
    for objective, capabilities in objective_specs.items():
        selected_id, canonical = objective_id(objective, capabilities)
        # C-v2 makes these corrected rows distinct from prior runs in which
        # the planning threshold was accidentally fixed at 0.1 while stopping
        # used DELTA (normally 0.01).
        selected_id = f"{selected_id}|C-v2[delta={DELTA}]"
        objective_aut = make_objective_automaton(aut, canonical)
        print(f"  objective={selected_id}")
        for horizon in (1, 2, 3):
            save_cell(topology, "C", selected_id, "CERT-plan", horizon,
                      objective_aut, make_policy_plan(H=horizon, delta=DELTA),
                      N_ABLATION[horizon], cache)


def stopping_episode(aut, theta_star, policy, stop_rule, delta, rng):
    """Paper interaction with action selection fixed and stopping varied."""
    ell = np.zeros(aut.K)
    node = aut.v0
    true_label = aut.label_idx[aut.phi[theta_star]]
    for t in range(TMAX):
        stop, declaration = stop_rule(ell, aut, delta)
        if stop:
            return declaration, t, declaration == true_label
        action = policy(aut, softmax(ell), node, rng)
        observation, next_node = aut.step(theta_star, node, action, rng)
        ell += np.log(aut.Wmat[(node, action)][:, observation])
        node = next_node
    stop, declaration = stop_rule(ell, aut, delta)
    if stop:
        return declaration, TMAX, declaration == true_label
    return None, TMAX, False


def existing_D_keys():
    if not OUT_D.exists():
        return set()
    with open(OUT_D, newline="") as f:
        return {
            (r["topology"], r["objective"], r["delta"], r["stopping_rule"])
            for r in csv.DictReader(f)
        }


def run_D_cell(aut, topology, delta, stopping_rule):
    policy = make_policy_plan(H=2, delta=delta)
    declared = correct = wrong = 0
    stopping_times = []
    per_config = []
    for theta_idx, theta_star in enumerate(aut.thetas):
        theta_declared = theta_correct = theta_wrong = 0
        theta_times = []
        for replicate in range(D_N_PER_CONFIG):
            # Pair the two stopping rules on the same random stream.  Their
            # paths are identical until one of them declares.
            rng = np.random.default_rng(np.random.SeedSequence(
                [SEED, int(delta * 1_000_000), theta_idx, replicate]
            ))
            declaration, tau, is_correct = stopping_episode(
                aut, theta_star, policy, STOP_RULES[stopping_rule], delta, rng
            )
            if declaration is None:
                continue
            declared += 1
            theta_declared += 1
            stopping_times.append(tau)
            theta_times.append(tau)
            if is_correct:
                correct += 1
                theta_correct += 1
            else:
                wrong += 1
                theta_wrong += 1
        per_config.append({
            "topology": topology,
            "delta": delta,
            "stopping_rule": stopping_rule,
            "theta": theta_star,
            "true_label": aut.phi[theta_star],
            "n_episodes": D_N_PER_CONFIG,
            "n_declared": theta_declared,
            "n_correct": theta_correct,
            "n_wrong": theta_wrong,
            "n_stalled": D_N_PER_CONFIG - theta_declared,
            "coverage": theta_declared / D_N_PER_CONFIG,
            "wrong_over_N": theta_wrong / D_N_PER_CONFIG,
            "stall_rate": (D_N_PER_CONFIG - theta_declared) / D_N_PER_CONFIG,
            "mean_stopping_time": float(np.mean(theta_times)) if theta_times else float("nan"),
            "stopping_time_sd": float(np.std(theta_times)) if theta_times else float("nan"),
        })
    total = aut.K * D_N_PER_CONFIG
    worst = max(per_config, key=lambda row: row["n_wrong"])
    summary = {
        "topology": topology,
        "delta": delta,
        "stopping_rule": stopping_rule,
        "n_per_config": D_N_PER_CONFIG,
        "total": total,
        "n_declared": declared,
        "n_correct": correct,
        "n_wrong": wrong,
        "n_stalled": total - declared,
        "coverage": declared / total,
        "wrong_over_KN": wrong / total,
        "stall_rate": (total - declared) / total,
        "correct_given_declaration": correct / declared if declared else float("nan"),
        "mean_stopping_time": float(np.mean(stopping_times)) if stopping_times else float("nan"),
        "stopping_time_sd": float(np.std(stopping_times)) if stopping_times else float("nan"),
        "worst_theta": worst["theta"],
        "worst_wrong_count": worst["n_wrong"],
        "worst_wrong_over_N": worst["wrong_over_N"],
    }
    return summary, per_config


def run_D(topology, aut, cache, objective_specs):
    """Delta and stopping-rule ablation for the proposed H=2 planner."""
    print(f"\n[{topology}] D: delta and stopping-rule ablation")
    for objective, capabilities in objective_specs.items():
        selected_id, canonical = objective_id(objective, capabilities)
        objective_aut = make_objective_automaton(aut, canonical)
        print(f"  objective={selected_id}")
        for delta in D_DELTAS:
            for stopping_rule in ("certified", "belief-label"):
                key = (topology, selected_id, str(delta), stopping_rule)
                if key in cache:
                    print(f"    delta={delta:g} {stopping_rule:13} [cached]")
                    continue
                started = time.time()
                row, per_config = run_D_cell(
                    objective_aut, topology, delta, stopping_rule
                )
                row["objective"] = selected_id
                for theta_row in per_config:
                    theta_row["objective"] = selected_id
                new_file = not OUT_D.exists()
                with open(OUT_D, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=D_FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
                new_per_config_file = not OUT_D_PER_CONFIG.exists()
                with open(OUT_D_PER_CONFIG, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=D_PER_CONFIG_FIELDS)
                    if new_per_config_file:
                        writer.writeheader()
                    writer.writerows(per_config)
                cache.add(key)
                print(f"    delta={delta:g} {stopping_rule:13} "
                  f"wrong/K*N={row['wrong_over_KN']:.4f} "
                      f"max-theta={row['worst_wrong_over_N']:.4f} "
                  f"stall={row['stall_rate']:.4f} "
                      f"tau={row['mean_stopping_time']:.1f} "
                      f"({time.time() - started:.0f}s)")


def main(which, topologies, objective_specs):
    if which in ("A", "B", "all"):
        require_scipy()
    cache = existing_keys()
    d_cache = existing_D_keys()
    for topology in topologies:
        aut = PAPER_TOPOLOGIES[topology]()
        if aut.K != 16 or len(aut.labels) != 4:
            raise ValueError(f"{topology} is not paper-comparable: "
                             f"K={aut.K}, labels={aut.labels}")
        if which in ("A", "all"):
            run_A(topology, aut, cache, objective_specs)
        if which in ("B", "all"):
            run_B(topology, aut, cache, objective_specs)
        if which in ("C", "all"):
            run_C(topology, aut, cache, objective_specs)
        if which in ("D", "all"):
            run_D(topology, aut, d_cache, objective_specs)
    print(f"\nwrote/cache-updated {OUT.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("A", "B", "C", "D", "all"),
                        nargs="?", default="B")
    parser.add_argument("--topology", action="append",
                        choices=sorted(PAPER_TOPOLOGIES))
    parser.add_argument(
        "--objective", action="append", choices=sorted(OBJECTIVE_PRESETS),
        help="Named capability objective for B; repeat for several."
    )
    parser.add_argument(
        "--capability", action="append", choices=CAPABILITIES,
        help="Build one custom B objective from these capabilities; overrides "
             "--objective and ACTIVE_OBJECTIVES."
    )
    args = parser.parse_args()
    if args.capability:
        capabilities = tuple(args.capability)
        objective_specs = {"+".join(capabilities): capabilities}
    else:
        names = args.objective or ACTIVE_OBJECTIVES
        objective_specs = {name: OBJECTIVE_PRESETS[name] for name in names}
    main(args.experiment, args.topology or ACTIVE_TOPOLOGIES, objective_specs)
