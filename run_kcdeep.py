"""Shared episode utilities and the paper's objective-directed experiment.

The headline topology comparison and stopping-rule ablation have their own
drivers.  This file runs Experiment 2: three KC-deep capability objectives
(decoy, cleanup, and their four-label combination), including the probe-type
composition used in Figure 1.

Run: ``python run_kcdeep.py``.
"""
from __future__ import annotations

import csv
import time
from math import sqrt
from pathlib import Path

import numpy as np

from cyber_automaton import build_killchain
from methods import (STOP_RULES, relabel, softmax,
                     make_policy_plan)
from baselines import build_baselines

# Reproducibility setting used by the cached reported experiment runs.
DELTA = 0.05
TMAX = 160
SEED = 424242
BASE = Path(__file__).resolve().parent

# Paper experiments use the same 100 repetitions per latent configuration for
# every method.
N_DEFAULT = 100
N_SLOW = 100

PROBE_TYPE = {"enum": "scan", "scannet": "scan", "adv_s": "advance",
              "adv_n": "advance", "tamper": "tamper", "retreat": "retreat",
              "wait": "locked"}
PTYPES = ["scan", "advance", "tamper", "retreat", "locked"]


def wilson(k, n):
    if n == 0:
        return float("nan")
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return half


def episode(aut, theta_star, policy, delta, horizon, rng, count=None):
    """One run under the certified stopping rule; optionally tally probe types."""
    sr = STOP_RULES["certified"]
    ell = np.zeros(aut.K)
    v = aut.v0
    true_label = aut.label_idx[aut.phi[theta_star]]
    for t in range(horizon):
        stop, decl = sr(ell, aut, delta)
        if stop:
            return decl, t, (decl == true_label)
        a = policy(aut, softmax(ell), v, rng)
        if count is not None:
            count[PROBE_TYPE.get(a, "other")] += 1
        y, vp = aut.step(theta_star, v, a, rng)
        ell += np.log(aut.Wmat[(v, a)][:, y])
        v = vp
    stop, decl = sr(ell, aut, delta)
    if stop:
        return decl, horizon, (decl == true_label)
    return None, horizon, False


def run_cell(aut, policy, n, rng, probes=False):
    ndecl = ncorr = 0
    taus = []
    ptally = {p: 0 for p in PTYPES}
    for th in aut.thetas:
        for _ in range(n):
            # Stateful sequential baselines (e.g. D-tracking) must start each
            # independent Monte-Carlo episode with fresh run statistics.
            reset_episode = getattr(policy, "reset_episode", None)
            if reset_episode is not None:
                reset_episode()
            cnt = {p: 0 for p in PTYPES} if probes else None
            decl, tau, ok = episode(aut, th, policy, DELTA, TMAX, rng, cnt)
            if decl is not None:
                ndecl += 1; taus.append(tau); ncorr += ok
            if probes:
                for p in PTYPES:
                    ptally[p] += cnt[p]
    tot = aut.K * n
    total_probes = sum(ptally.values()) or 1
    out = dict(n_per_cfg=n, total=tot, n_decl=ndecl,
               coverage=ndecl / tot, cov_ci=wilson(ndecl, tot),
               correct_given=(ncorr / ndecl if ndecl else float("nan")),
               accuracy=ncorr / tot, acc_ci=wilson(ncorr, tot),
               mean_tau=float(np.mean(taus)) if taus else float("nan"),
               tau_sd=float(np.std(taus)) if taus else float("nan"))
    if probes:
        for p in PTYPES:
            out[f"frac_{p}"] = ptally[p] / total_probes
    return out


FIELDS = ["experiment", "objective", "variant", "method", "H", "coverage",
          "cov_ci", "correct_given", "accuracy", "acc_ci", "mean_tau", "tau_sd",
          "n_per_cfg", "n_decl", "total"] + [f"frac_{p}" for p in PTYPES]


def append_csv(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def objectives(aut):
    det_decoy = {t: ("decoy" if int(t[5]) else "nodecoy") for t in aut.thetas}
    det_clean = {t: ("cleanup" if int(t[7]) else "clean") for t in aut.thetas}
    return {"det-decoy": relabel(aut, det_decoy),
            "det-cleanup": relabel(aut, det_clean),
            "full": aut}


def hdr():
    print(f"{'method':16} {'H':>2} {'cov':>6} {'corr':>6} {'acc':>6} "
          f"{'tau':>6} {'N':>4}  time")


def show(name, H, r, dt):
    print(f"{name:16} {H:>2} {r['coverage']:6.3f} {r['correct_given']:6.3f} "
          f"{r['accuracy']:6.3f} {r['mean_tau']:6.1f} {r['n_per_cfg']:>4}  {dt:.0f}s")


def run_objective_directed_experiment():
    """Run Table 2 and collect the proposed policy's Figure 1 probe counts."""
    path = BASE / "results_objective_directed.csv"
    aut = build_killchain(depth=7, priv_stage=4, reversible=True)
    for oname, oaut in objectives(aut).items():
        ext = build_baselines()
        methods = [
            ("CERT-plan", make_policy_plan(H=2, delta=DELTA), 2, N_SLOW),
            ("ALINE", ext["ALINE"], 0, N_DEFAULT),
            ("SMC2", ext["SMC2"], 0, N_DEFAULT),
            ("BayesAFD", ext["BayesAFD"], 0, N_DEFAULT),
            ("TrackAndStop", ext["TrackAndStop"], 0, N_DEFAULT),
        ]
        print(f"\n=== Objective-directed experiment [{oname}] labels={oaut.labels} ===")
        hdr()
        for name, pol, H, n in methods:
            rng = np.random.default_rng(SEED)
            t0 = time.time()
            r = run_cell(oaut, pol, n, rng, probes=True)
            dt = time.time() - t0
            show(name, H, r, dt)
            append_csv(path, dict(experiment="objective-directed", objective=oname,
                                  variant="reversible", method=name, H=H, **r))


def main():
    print(f"KC-deep 4-label  delta={DELTA} TMAX={TMAX} seed={SEED}")
    run_objective_directed_experiment()
    print("\ndone; CSV in", BASE / "results_objective_directed.csv")


if __name__ == "__main__":
    main()
