"""SOTA external baselines for the capability-identification experiments.

DESIGN CONTRACT (matches methods.py):
  A baseline is an ACTION-SELECTION policy with signature
        policy(aut, b, v, rng, depth=0) -> action_name
  It is run through the shared episode driver with a FIXED stopping rule
  (stop_certified) and the shared log-likelihood belief `ell`. Thus only action
  selection differs across methods -- isolating each method's contribution, per
  the reviewer-airtight protocol:
    (1) same stopping rule + likelihood for everyone;
    (2) every policy only ever sees aut.actions[v] (the feasible mask), so a
        method fails by *planning toward foreclosed evidence*, not by being
        handed an illegal action.

Each baseline reduces a published method to the decision rule it would apply in
our finite-theta, discrete-observation controlled automaton. Reductions are
documented per-function so the mapping is auditable.

Grouping (headline comparators):
  Fixed-confidence identification
    - Track-and-Stop            (Garivier & Kaufmann, COLT 2016)
    - Sticky Track-and-Stop     (Degenne & Koolen,   NeurIPS 2019)
  Amortized / policy-based design
    - ALINE                     (Huang et al.,       NeurIPS 2025)
    - Inside-Out SMC^2          (Iqbal et al.,       ICML 2024)
  Belief-space planning
    - rho-POMDP + POMCP (EIG)   (Araya-Lopez 2010 / Silver-Veness 2010)
"""
from __future__ import annotations

import numpy as np

from methods import entropy, ig_c, label_posterior, softmax


# =====================================================================
# helpers shared by the baselines
# =====================================================================
def _predictive(aut, b, v, a):
    """Posterior-predictive over observations: bar_W_b(.|v,a)  -> shape (ny,)."""
    return b @ aut.Wmat[(v, a)]


def _posterior_after(aut, b, v, a, y):
    """One-step Bayes update of the config posterior given (v,a,y)."""
    w = aut.Wmat[(v, a)][:, y]
    bp = b * w
    s = bp.sum()
    return bp / s if s > 0 else b


def _argmax_feasible(acts, vals, rng):
    vals = np.asarray(vals, float)
    best = np.flatnonzero(vals >= vals.max() - 1e-12)
    return acts[rng.choice(best)]


def _label_vec(aut):
    return aut._labvec


# ---------------------------------------------------------------------
# Local KL d_a(theta, theta') = KL( W_theta(.|v,a) || W_theta'(.|v,a) ),
# the paper's per-step expected evidence. TaS's oracle allocation is defined on
# exactly this divergence (G&K use the per-arm KL between the MLE and each
# alternative). Precompute ALL of them ONCE per automaton, so the sampling rule
# costs no per-step KL/Chernoff evaluations.
# ---------------------------------------------------------------------
def _precompute_chernoff(aut, n_grid=9):
    """Return cher[(v,a)] -> (K,K) symmetric matrix of the one-probe Chernoff
    information between every config pair at (v,a). Computed ONCE per automaton
    so the AFD policy costs no per-step exp/log grid search (the source of the
    ~4s/episode blow-up)."""
    ss = np.linspace(0.1, 0.9, n_grid)[:, None, None]      # (grid,1,1)
    cher = {}
    for v in aut.nodes:
        for a in aut.actions[v]:
            M = aut.Wmat[(v, a)]                            # (K, ny)
            # bc[s,i,j] = sum_y M_i^s M_j^{1-s}  -> Chernoff = max_s -log bc
            Ms = M[None, :, :] ** ss                        # (grid,K,ny)
            M1 = M[None, :, :] ** (1.0 - ss)                # (grid,K,ny)
            bc = np.einsum("six,sjx->sij", Ms, M1)          # (grid,K,K)
            C = np.max(-np.log(bc + 1e-300), axis=0)        # (K,K)
            np.maximum(C, 0.0, out=C)
            cher[(v, a)] = C
    return cher


def _precompute_localKL(aut):
    """Return dvec[(v,a)] -> (K,K) array of d_a(theta_i, theta_j)."""
    dvec = {}
    for v in aut.nodes:
        for a in aut.actions[v]:
            M = aut.Wmat[(v, a)]                       # (K, ny)
            logM = np.log(M)
            # KL(row_i || row_j) = sum_y M_i (log M_i - log M_j)
            # = sum_y M_i log M_i  -  M_i . logM_j^T
            ent_i = (M * logM).sum(1)                  # (K,)  = sum_y M_i log M_i
            cross = M @ logM.T                         # (K,K) = sum_y M_i log M_j
            D = ent_i[:, None] - cross                 # (K,K)
            np.maximum(D, 0.0, out=D)                  # clip tiny negatives
            dvec[(v, a)] = D
    return dvec


def _oracle_allocation(dmat_by_action, rival_idx, i_hat):
    """Solve the Track-and-Stop oracle allocation via its epigraph LP:

        max_{w in simplex, z}  z
        s.t.  sum_a w_a * d_a(theta_hat, theta')  >=  z   for every rival theta'
              sum_a w_a = 1,   w >= 0.

    This is EXACTLY G&K's  w*(theta_hat) = argmax_w min_{theta'} sum_a w_a d_a,
    the max-min divergence allocation -- NOT a per-action normalization. Returns
    w over the given action list (length = len(dmat_by_action)).

    dmat_by_action : list over actions of the (K,K) local-KL matrix at (v,a).
    rival_idx      : indices of alternative configs to separate theta_hat from.
    """
    from scipy.optimize import linprog
    A = len(dmat_by_action)
    if A == 1 or not rival_idx:
        return np.ones(A) / A
    # variables x = [w_0..w_{A-1}, z]; maximize z  <=>  minimize -z
    c = np.zeros(A + 1); c[-1] = -1.0
    # constraint per rival:  z - sum_a w_a d_a(i_hat, rival) <= 0
    G = []
    for r in rival_idx:
        row = np.zeros(A + 1)
        for ai, D in enumerate(dmat_by_action):
            row[ai] = -D[i_hat, r]                     # -w_a coefficient
        row[-1] = 1.0                                  # +z
        G.append(row)
    A_ub = np.array(G); b_ub = np.zeros(len(G))
    A_eq = np.zeros((1, A + 1)); A_eq[0, :A] = 1.0     # sum_a w_a = 1
    b_eq = np.array([1.0])
    bounds = [(0.0, 1.0)] * A + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return np.ones(A) / A                          # safe fallback
    w = np.clip(res.x[:A], 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.ones(A) / A


# =====================================================================
# 1. Track-and-Stop  (Garivier & Kaufmann, COLT 2016)
# =====================================================================
# Reduction (faithful to G&K 2016). TaS targets FULL identification of theta:
#   (a) MLE            theta_hat = argmax_i b_i;
#   (b) oracle alloc   w*(theta_hat) = argmax_{w in Delta} min_{theta' != hat}
#                                      sum_a w_a d_a(theta_hat, theta')
#                      -- solved EXACTLY by the max-min LP in _oracle_allocation,
#                      NOT by normalizing per-action scores;
#   (c) D-tracking     play argmax_a ( t*w*_a - N_a(t) ), with forced exploration
#                      sqrt(t) so no feasible action is starved (G&K Sec. 3).
# An "arm" is a feasible (node,action); the allocation is over A(v). Foreclosed
# witnesses never enter A(v), so the tracker chases an allocation whose mass sits
# on now-unreachable arms -> the structural disadvantage of Thm 4.
#
# The GLR STOPPING rule of G&K is intentionally replaced by stop_certified
# (shared across all baselines), so only the SAMPLING rule is under test here.
def make_track_and_stop():
    counts = {}                 # (v,a) -> times played, for D-tracking
    dvec = {}                   # aut id -> precomputed local-KL matrices
    lp_cache = {}               # (v, i_hat, rival_key) -> w* over acts

    def policy(aut, b, v, rng, depth=0):
        key = id(aut)
        if key not in dvec:
            dvec[key] = _precompute_localKL(aut)          # once per automaton
        D = dvec[key]
        acts = aut.actions[v]
        t = sum(counts.get((v, a), 0) for a in acts) + 1
        # forced exploration: if some feasible arm is under-sampled vs sqrt(t)
        n = np.array([counts.get((v, a), 0) for a in acts], float)
        under = np.flatnonzero(n < np.sqrt(t) - 1.0)
        if len(under):
            a = acts[int(under[int(rng.integers(len(under)))])]
            counts[(v, a)] = counts.get((v, a), 0) + 1
            return a
        # oracle allocation w* against ALL rivals (full identification), cached
        i_hat = int(b.argmax())
        rival = tuple(j for j in range(aut.K) if j != i_hat)
        ck = (v, i_hat, rival)
        if ck not in lp_cache:
            lp_cache[ck] = _oracle_allocation([D[(v, a)] for a in acts],
                                              rival, i_hat)
        w = lp_cache[ck]
        deficit = w * t - n                                # D-tracking
        a = acts[int(rng.choice(np.flatnonzero(deficit >= deficit.max() - 1e-12)))]
        counts[(v, a)] = counts.get((v, a), 0) + 1
        return a

    # D-tracking statistics belong to one sequential identification run.  The
    # caller invokes this before each independently simulated episode; keep
    # the automaton-level KL and LP caches, which are episode-independent.
    def reset_episode():
        counts.clear()

    policy.reset_episode = reset_episode
    return policy


# =====================================================================
# 2. Sticky Track-and-Stop  (Degenne & Koolen, NeurIPS 2019)
# =====================================================================
# Reduction (faithful to Degenne & Koolen 2019). The multiple-correct-answers
# version, and the closest external match to us: an "answer" is a capability
# LABEL, many configs share one answer. Sticky-TaS fixes the current best answer
# i(t) = phi(theta_hat) ("sticky" = it does not chase a wandering argmax) and
# computes the allocation ONLY against configs with a DIFFERENT label -- exactly
# Alt_phi(theta_hat). Same LP as TaS, but the rival set is the cross-label set,
# so it never spends probes separating same-label configs. Still an AVERAGE
# (occupancy) allocation, hence still exposed on irreversible branches (Thm 4).
def make_sticky_track_and_stop():
    counts = {}
    dvec = {}
    lp_cache = {}

    def policy(aut, b, v, rng, depth=0):
        key = id(aut)
        if key not in dvec:
            dvec[key] = _precompute_localKL(aut)
        D = dvec[key]
        labv = _label_vec(aut)
        acts = aut.actions[v]
        t = sum(counts.get((v, a), 0) for a in acts) + 1
        n = np.array([counts.get((v, a), 0) for a in acts], float)
        under = np.flatnonzero(n < np.sqrt(t) - 1.0)
        if len(under):
            a = acts[int(under[int(rng.integers(len(under)))])]
            counts[(v, a)] = counts.get((v, a), 0) + 1
            return a
        i_hat = int(b.argmax())
        c_hat = labv[i_hat]                                # sticky answer = label
        rival = tuple(j for j in range(aut.K) if labv[j] != c_hat)  # Alt_phi
        ck = (v, i_hat, rival)
        if ck not in lp_cache:
            lp_cache[ck] = _oracle_allocation([D[(v, a)] for a in acts],
                                              rival, i_hat)
        w = lp_cache[ck]
        deficit = w * t - n
        a = acts[int(rng.choice(np.flatnonzero(deficit >= deficit.max() - 1e-12)))]
        counts[(v, a)] = counts.get((v, a), 0) + 1
        return a

    # As above, reset only the run-specific tracking counts between episodes.
    def reset_episode():
        counts.clear()

    policy.reset_episode = reset_episode
    return policy


# =====================================================================
# 3. ALINE  (Huang et al., NeurIPS 2025)
# =====================================================================
# Reduction. ALINE trains a transformer via RL whose reward is self-estimated
# information gain, and can TARGET a subset of parameters (nuisance-aware). In
# our finite setting the "self-estimated IG toward the target subset phi" is
# computed exactly from the posterior: it is the one-step capability information
# gain IG_C. A full transformer amortizer is out of scope; the faithful,
# non-neural stand-in is ALINE's greedy self-estimated-IG DECISION RULE on the
# targeted subset. (This coincides with the paper's own greedy-IG_C policy; we
# name it here to attribute it as the ALINE comparator.)
def policy_aline(aut, b, v, rng, depth=0):
    acts = aut.actions[v]
    vals = [ig_c(aut, b, v, a) for a in acts]           # target = phi (nuisance-aware)
    return _argmax_feasible(acts, vals, rng)


# =====================================================================
# 4. Inside-Out SMC^2 / Nesting Particle Filters  (Iqbal et al., ICML 2024)
# =====================================================================
def make_io_smc2_style(n_outer=6, n_inner=2, horizon=2, beta=2.0):
    """Nested, risk-sensitive rollout baseline inspired by Inside-Out SMC^2.

    This is intentionally not presented as the authors' Julia implementation.
    For the finite automata here, it replaces continuous particle filters by
    particles over the finite latent-profile posterior, then nests simulated
    future observation trajectories below each particle.  Candidate first
    actions are ranked by an exponential-utility (risk-sensitive) terminal
    *label* information gain over a finite horizon.  Later rollout actions use
    greedy label information gain as the proposal policy.

    The approximation is useful because it is non-myopic and particle-based,
    while remaining auditable and computationally bounded for the paper suite.
    """
    if n_outer < 1 or n_inner < 1 or horizon < 1 or beta <= 0:
        raise ValueError("n_outer, n_inner, horizon, and beta must be positive")

    def label_H(aut, b):
        return entropy(label_posterior(b, aut._labvec, len(aut.labels)))

    def choose_proposal(aut, b, v, rng):
        acts = aut.actions[v]
        vals = np.array([ig_c(aut, b, v, a) for a in acts])
        return _argmax_feasible(acts, vals, rng)

    def rollout(aut, b0, v0, theta_idx, first_action, rng):
        b = b0.copy()
        v = v0
        h0 = label_H(aut, b)
        for step in range(horizon):
            action = first_action if step == 0 else choose_proposal(aut, b, v, rng)
            M = aut.Wmat[(v, action)]
            y = int(rng.choice(aut.ny, p=M[theta_idx]))
            b *= M[:, y]
            mass = b.sum()
            if mass <= 0:  # common-support kernels make this unreachable.
                return 0.0
            b /= mass
            v = aut.trans[(v, action)][y]
        return h0 - label_H(aut, b)

    def policy(aut, b, v, rng, depth=0):
        # Outer SMC population: equally weighted resampling from the current
        # posterior over the finite latent-profile state.
        theta_particles = rng.choice(aut.K, size=n_outer, p=b)
        acts = aut.actions[v]
        scores = []
        for action in acts:
            gains = np.empty(n_outer * n_inner)
            q = 0
            for theta_idx in theta_particles:
                for _ in range(n_inner):
                    gains[q] = rollout(aut, b, v, int(theta_idx), action, rng)
                    q += 1
            # Exponential utility is the risk-sensitive aggregation used for
            # design selection.  Stabilization avoids overflow.
            z = beta * gains
            scores.append(float((z.max() + np.log(np.exp(z - z.max()).mean())) / beta))
        return _argmax_feasible(acts, scores, rng)

    return policy


# =====================================================================
# 5. Greedy pairwise-Chernoff discrimination
# =====================================================================
# This is a deliberately descriptive baseline, not an implementation of an
# external active-fault-diagnosis method.  It greedily maximizes a
# belief-weighted mean pairwise Chernoff step.  It does not solve the
# chance-constrained, finite-horizon input-design problem of Guo et al. (2023).
#
# Implementation: the (K,K) Chernoff matrix per (node,action) is precomputed
# ONCE (see _precompute_chernoff); per step the score of action a is the
# belief-weighted upper-triangular sum  sum_{i<j} b_i b_j C_a[i,j], evaluated as
# a single einsum. This removes the per-step exp/log grid search that made the
# naive version ~4 s/episode.
def make_greedy_pairwise_chernoff(target="full-profile"):
    """Greedy pairwise-Chernoff action rule with an explicit target.

    ``full-profile`` is the original fault-mode reduction: every pair of
    latent profiles contributes to the Chernoff-risk score.  ``label`` is the
    task-aligned alternative for capability identification: only pairs whose
    requested labels differ contribute.  The latter prevents the policy from
    spending probes on nuisance profile coordinates that cannot change the
    declaration.
    """
    if target not in {"full-profile", "label"}:
        raise ValueError("Chernoff target must be 'full-profile' or 'label'")
    cher = {}                          # id(aut) -> {(v,a): (K,K) Chernoff}

    def policy(aut, b, v, rng, depth=0):
        key = id(aut)
        if key not in cher:
            cher[key] = _precompute_chernoff(aut)
        C = cher[key]
        acts = aut.actions[v]
        bb = np.outer(b, b)                            # (K,K) pair weights
        iu = np.triu_indices(aut.K, k=1)               # i<j
        w_pairs = bb[iu]
        if target == "label":
            labels = _label_vec(aut)
            w_pairs = w_pairs * (labels[iu[0]] != labels[iu[1]])
        wsum = w_pairs.sum()
        vals = []
        for a in acts:
            if wsum <= 0:
                vals.append(0.0)
                continue
            vals.append(float((w_pairs * C[(v, a)][iu]).sum() / wsum))
        return _argmax_feasible(acts, vals, rng)

    return policy


# Historical name retained exactly for reproducibility of prior experiments.
# A closer chance-constrained AFD adaptation must use a distinct method label.
def make_bayes_afd(target="full-profile"):
    return make_greedy_pairwise_chernoff(target=target)


# =====================================================================
# 6. rho-POMDP + POMCP with EIG reward
#    (Araya-Lopez et al. 2010 / Silver & Veness 2010 / Ye et al. 2017)
# =====================================================================
# Reduction. The "why not just plan in belief space?" baseline. Belief-state MDP
# with an information-gain reward (rho-POMDP), solved online by Monte-Carlo tree
# search (POMCP-style rollouts over the belief). It is belief-AWARE, so beating
# it is the strongest result -- and it fails our way: rollouts value a branch by
# its EXPECTED (rollout-averaged) info, so it happily splits mass across mutually
# exclusive irreversible branches. We give a compact, dependency-free POMCP:
# root UCB over feasible actions, random rollouts to a fixed depth, reward =
# realized IG_C accrued along each simulation.
def make_rho_pomcp(n_sim=64, depth=6, c_uct=1.5, gamma=1.0):
    def _rollout(aut, b, v, d, rng):
        if d == 0:
            return 0.0
        acts = aut.actions[v]
        a = acts[int(rng.integers(len(acts)))]
        r = ig_c(aut, b, v, a)                          # rho-reward = info gain
        pred = _predictive(aut, b, v, a)
        y = int(rng.choice(aut.ny, p=pred / pred.sum()))
        bp = _posterior_after(aut, b, v, a, y)
        vp = aut.trans[(v, a)][y]
        return r + gamma * _rollout(aut, bp, vp, d - 1, rng)

    def policy(aut, b, v, rng, depth_arg=0):
        acts = aut.actions[v]
        Q = np.zeros(len(acts))
        N = np.zeros(len(acts))
        for _ in range(n_sim):
            # UCB action selection at the root
            unseen = np.flatnonzero(N == 0)
            if len(unseen):
                ai = int(unseen[0])
            else:
                ucb = Q / N + c_uct * np.sqrt(np.log(N.sum() + 1) / N)
                ai = int(ucb.argmax())
            a = acts[ai]
            r = ig_c(aut, b, v, a)
            pred = _predictive(aut, b, v, a)
            y = int(rng.choice(aut.ny, p=pred / pred.sum()))
            bp = _posterior_after(aut, b, v, a, y)
            vp = aut.trans[(v, a)][y]
            ret = r + gamma * _rollout(aut, bp, vp, depth - 1, rng)
            N[ai] += 1
            Q[ai] += ret
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(N > 0, Q / N, -np.inf)
        return acts[int(mean.argmax())]

    return policy


# =====================================================================
# registry: name -> factory-or-function (headline external baselines)
# =====================================================================
def build_baselines(bayes_target="full-profile"):
    """Return {name: policy_callable}. Factories are instantiated fresh so any
    internal state (tracking counts, tree stats) does not leak across cells."""
    return {
        "TrackAndStop":       make_track_and_stop(),
        "StickyTaS":          make_sticky_track_and_stop(),
        "ALINE":              policy_aline,
        # The submitted paper's SMC2 rows use the practical nested rollout
        # adaptation (3 outer particles, 2 inner trajectories, horizon 2).
        "SMC2":               make_io_smc2_style(
            n_outer=3, n_inner=2, horizon=2, beta=2.0),
        "BayesAFD":           make_bayes_afd(target=bayes_target),
        "rhoPOMCP":           make_rho_pomcp(n_sim=64, depth=6),
    }
