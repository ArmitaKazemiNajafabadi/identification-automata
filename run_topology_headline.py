"""Time-bounded headline comparison over selected paper-comparable topologies.

Each topology/method cell runs in its own process. A cell exceeding TIMEOUT_S
is recorded as a timeout and does not block the remaining comparisons.

Examples:
  python run_topology_headline.py
  python run_topology_headline.py --topology KC-grid-sparse --objective cleanup+decoy
  python run_topology_headline.py --retry-timeouts --timeout 3600
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from capability_objectives import CAPABILITIES, OBJECTIVE_PRESETS, make_objective_automaton
from cyber_automaton import PAPER_TOPOLOGIES
from run_kcdeep import DELTA, N_DEFAULT, N_SLOW, SEED, run_cell

BASE = Path(__file__).resolve().parent
OUT = BASE / "results_topology_headline.csv"
TIMEOUT_S = 30 * 60
BALANCED_OUT = BASE / "results_topology_balanced.csv"

# The five structures reported in Table 1.
ACTIVE_TOPOLOGIES = [
    "KC-short", "KC-deep", "KC-foreclose", "KC-safe-risky", "KC-grid-sparse",
]

ALL_METHODS = (
    "CERT-plan", "random", "ALINE", "SMC2", "BayesAFD",
    "TrackAndStop", "StickyTaS", "rhoPOMCP",
)

METHODS = ALL_METHODS
#     "TrackAndStop", "StickyTaS",
# )

FIELDS = [
    "topology", "objective", "method", "status", "runtime_s", "H",
    "n_per_cfg", "total", "n_decl", "coverage", "correct_given", "accuracy",
    "mean_tau", "tau_sd", "message",
]


def objective_id(name, capabilities):
    canonical = tuple(cap for cap in CAPABILITIES if cap in capabilities)
    return f"{name}[caps={'+'.join(canonical)}]", canonical


def make_method(name, n_per_cfg=N_DEFAULT, rho_n_sim=10, rho_depth=2,
                bayes_target="full-profile"):
    from baselines import build_baselines, make_rho_pomcp
    from methods import make_policy_plan, policy_greedy, policy_random

    if name == "CERT-plan":
        return make_policy_plan(H=2, delta=DELTA), 2, n_per_cfg
    if name == "greedy":
        return policy_greedy, 0, n_per_cfg
    if name == "random":
        return policy_random, 0, n_per_cfg
    if name == "rhoPOMCP":
        return make_rho_pomcp(n_sim=rho_n_sim, depth=rho_depth), 0, n_per_cfg
    ext = build_baselines(bayes_target=bayes_target)
    return ext[name], 0, n_per_cfg


def worker(topology, objective_name, capabilities, method, n_per_cfg=N_DEFAULT,
           rho_n_sim=10, rho_depth=2, bayes_target="full-profile"):
    aut = PAPER_TOPOLOGIES[topology]()
    objective_aut = make_objective_automaton(aut, capabilities)
    policy, horizon, n_per_cfg = make_method(
        method, n_per_cfg=n_per_cfg, rho_n_sim=rho_n_sim, rho_depth=rho_depth,
        bayes_target=bayes_target)
    started = time.time()
    result = run_cell(objective_aut, policy, n_per_cfg, np.random.default_rng(SEED))
    return {
        "topology": topology,
        "objective": objective_name,
        "method": method,
        "status": "complete",
        "runtime_s": time.time() - started,
        "H": horizon,
        **result,
        "message": "",
    }


def load_cache():
    if not OUT.exists():
        return {}
    with open(OUT, newline="") as f:
        return {
            (r["topology"], r["objective"], r["method"]): r
            for r in csv.DictReader(f)
            # Ignore malformed legacy rows such as single-character methods.
            if r["method"] in ALL_METHODS
        }


def append_row(row):
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def replace_row(row):
    """Atomically replace one cached cell while preserving all other rows."""
    if not OUT.exists():
        append_row(row)
        return
    key = (row["topology"], row["objective"], row["method"])
    with open(OUT, newline="") as f:
        kept = [old for old in csv.DictReader(f)
                if (old["topology"], old["objective"], old["method"]) != key]
    tmp = OUT.with_suffix(OUT.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
        writer.writerow(row)
    tmp.replace(OUT)


def run_parent(topologies, selected_objective, timeout_s, retry_timeouts, methods,
               force=False, n_per_cfg=N_DEFAULT, rho_n_sim=10, rho_depth=2,
               bayes_target="full-profile", replace=False):
    objective_name, capabilities = selected_objective
    cache = load_cache()
    for topology in topologies:
        for method in methods:
            key = (topology, objective_name, method)
            cached = cache.get(key)
            if cached and not force and (cached["status"] == "complete" or not retry_timeouts):
                print(f"{topology:20} {method:16} [{cached['status']}]")
                continue
            command = [
                sys.executable, str(Path(__file__).resolve()), "--worker",
                "--topology", topology, "--objective-id", objective_name,
                "--capabilities", ",".join(capabilities), "--method", method,
                "--n-per-config", str(n_per_cfg), "--rho-n-sim", str(rho_n_sim),
                "--rho-depth", str(rho_depth), "--bayes-target", bayes_target,
            ]
            started = time.time()
            try:
                completed = subprocess.run(
                    command, cwd=BASE, capture_output=True, text=True,
                    timeout=timeout_s, check=True,
                )
                row = json.loads(completed.stdout.strip().splitlines()[-1])
                print(f"{topology:20} {method:16} complete "
                      f"({row['runtime_s']:.0f}s)")
            except subprocess.TimeoutExpired:
                row = {
                    "topology": topology, "objective": objective_name,
                    "method": method, "status": "timeout",
                    "runtime_s": time.time() - started, "message": (
                        f"exceeded {timeout_s}s; rerun with --retry-timeouts "
                        "and a larger --timeout"
                    ),
                }
                print(f"{topology:20} {method:16} TIMEOUT")
            except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
                stderr = getattr(exc, "stderr", "") or str(exc)
                row = {
                    "topology": topology, "objective": objective_name,
                    "method": method, "status": "error",
                    "runtime_s": time.time() - started, "message": stderr[-1000:],
                }
                print(f"{topology:20} {method:16} ERROR")
            if replace:
                replace_row(row)
            else:
                append_row(row)
            cache[key] = row


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", action="append", choices=sorted(PAPER_TOPOLOGIES))
    parser.add_argument("--objective", choices=sorted(OBJECTIVE_PRESETS),
                        default="cleanup+decoy")
    parser.add_argument("--capability", action="append", choices=CAPABILITIES)
    parser.add_argument("--method", action="append", choices=ALL_METHODS)
    parser.add_argument("--timeout", type=int, default=TIMEOUT_S)
    parser.add_argument("--retry-timeouts", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="rerun cells even when a completed cached result exists")
    parser.add_argument("--replace", action="store_true",
                        help="rerun and replace the matching cached CSV row")
    parser.add_argument("--balanced", action="store_true",
                        help="run all topologies and methods with 100 episodes per configuration")
    parser.add_argument("--n-per-config", type=int, default=N_DEFAULT)
    parser.add_argument("--rho-n-sim", type=int, default=10)
    parser.add_argument("--rho-depth", type=int, default=2)
    parser.add_argument("--bayes-target", choices=("full-profile", "label"),
                        default="full-profile",
                        help="historical BayesAFD target setting for reproducibility")
    parser.add_argument("--out", type=Path,
                        help="CSV destination; defaults to the headline cache")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--objective-id")
    parser.add_argument("--capabilities")
    args = parser.parse_args()
    return args


def main():
    global OUT
    args = parse_args()
    if args.out:
        OUT = args.out
    elif args.balanced:
        OUT = BALANCED_OUT
        # Balanced defaults are applied only when the user did not explicitly
        # request a different compute budget on the command line.
        if "--n-per-config" not in sys.argv:
            args.n_per_config = 100
        if "--rho-n-sim" not in sys.argv:
            args.rho_n_sim = 25
        if "--rho-depth" not in sys.argv:
            args.rho_depth = 2
    if args.worker:
        capabilities = tuple(args.capabilities.split(","))
        print(json.dumps(worker(args.topology[0], args.objective_id, capabilities,
                                args.method[0], args.n_per_config,
                                args.rho_n_sim, args.rho_depth,
                                args.bayes_target)))
        return
    if args.capability:
        objective = objective_id("+".join(args.capability), tuple(args.capability))
    else:
        objective = objective_id(args.objective, OBJECTIVE_PRESETS[args.objective])
    topologies = args.topology or (tuple(PAPER_TOPOLOGIES) if args.balanced else ACTIVE_TOPOLOGIES)
    methods = args.method or (ALL_METHODS if args.balanced else METHODS)
    if isinstance(methods, str):
        methods = (methods,)
    # Include non-legacy sampling choices in the cache identity.  This prevents
    # a balanced 100-episode, rho=25 run from being reused as a legacy result,
    # while retaining the original headline cache behaviour by default.
    if args.balanced or (args.n_per_config, args.rho_n_sim, args.rho_depth) != (N_DEFAULT, 10, 2):
        objective = (f"{objective[0]}|n={args.n_per_config}|rho={args.rho_n_sim}"
                     f"|depth={args.rho_depth}", objective[1])
    if args.bayes_target != "full-profile":
        objective = (f"{objective[0]}|bayes={args.bayes_target}", objective[1])
    run_parent(topologies, objective, args.timeout, args.retry_timeouts, methods,
               force=args.force or args.replace, n_per_cfg=args.n_per_config,
               rho_n_sim=args.rho_n_sim, rho_depth=args.rho_depth,
               bayes_target=args.bayes_target, replace=args.replace)


if __name__ == "__main__":
    main()
