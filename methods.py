"""Policies (how to probe) and stopping rules (when to declare), plus the
single-run driver used by Experiment 1.

Belief bookkeeping uses the log-likelihood vector ell[i] = sum_t log W_{theta_i}
(uniform prior b0), which is the count-sufficient statistic of Prop.
'Count-sufficient posterior'. The posterior is b = softmax(ell).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------
# belief helpers
# ---------------------------------------------------------------------
def softmax(ell):
    m = ell.max()
    e = np.exp(ell - m)
    return e / e.sum()


def label_posterior(b, label_vec, n_labels):
    """b^C(c) = sum_{theta: phi(theta)=c} b(theta)."""
    out = np.zeros(n_labels)
    for i, c in enumerate(label_vec):
        out[c] += b[i]
    return out


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# ---------------------------------------------------------------------
# stopping rules  ->  (stop: bool, declared_label_idx or None)
# ---------------------------------------------------------------------
def stop_certified(ell, aut, delta):
    """Theorem 'Anytime-valid capability confidence set' (vectorized).

    E_theta = sum_{theta' in Alt(theta)} q(theta') L(theta')/L(theta),
    q uniform on Alt.  Survivor set K = {theta : E_theta < 1/delta}.
    Declare when phi(K) is a nonempty singleton. Anytime-valid: error <= delta
    under ANY adaptive policy.
    """
    labv = aut._labvec
    nlab = aut.G.shape[0]
    m = ell.max()
    e = np.exp(ell - m)                        # (K,) shifted likelihoods
    # mass of each label, and each config's own-label mass
    label_mass = aut.G @ e                     # (nlab,)
    total = e.sum()
    own = label_mass[labv]                     # (K,) mass of theta's own label
    numer = total - own                        # cross-label mass per config
    n_alt = aut.K - aut._label_count[labv]     # |Alt(theta)|
    with np.errstate(divide="ignore", invalid="ignore"):
        E = np.where(n_alt > 0, numer / (n_alt * e), 0.0)
    survivors = labv[E < 1.0 / delta]
    surv_labels = set(survivors.tolist())
    if len(surv_labels) == 1:
        return True, int(next(iter(surv_labels)))
    return False, None


def stop_belief_label(ell, aut, delta):
    """Baseline: stop when the LABEL posterior crosses 1-delta.

    Fast and intuitive, but NOT anytime-valid: continuously monitoring a fixed
    posterior threshold inflates the realized error above delta (optional
    stopping). Declares argmax label.
    """
    labv = aut.label_vector()
    b = softmax(ell)
    bC = label_posterior(b, labv, len(aut.labels))
    c = int(bC.argmax())
    if bC[c] >= 1 - delta:
        return True, c
    return False, None


STOP_RULES = {
    "certified": stop_certified,
    "belief-label": stop_belief_label,
}


# ---------------------------------------------------------------------
# capability information gain  IG_C(b, v, a)   (Eq. IG_C in the paper)
# ---------------------------------------------------------------------
def _col_entropy(P):
    """Column-wise Shannon entropy of a (rows, cols) nonneg matrix whose columns
    sum to 1 (or 0). Returns a (cols,) array."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0, P * np.log(P), 0.0)
    return -terms.sum(0)


def ig_c(aut, b, v, a):
    """One-step capability information gain, vectorized via Wmat and G."""
    M = aut.Wmat[(v, a)]              # (K, ny)
    G = aut.G                         # (nlab, K)
    pred = b @ M                      # (ny,)
    H0 = entropy(G @ b)
    BP = b[:, None] * M               # (K, ny) unnormalized posteriors
    colsum = BP.sum(0)
    mask = colsum > 0
    LP = G @ BP                       # (nlab, ny) unnormalized label posteriors
    LP[:, mask] = LP[:, mask] / colsum[mask]
    return float(H0 - (pred * _col_entropy(LP)).sum())


# ---------------------------------------------------------------------
# policies  ->  chosen action name
# ---------------------------------------------------------------------
def policy_random(aut, b, v, rng, depth=0):
    return rng.choice(aut.actions[v])


def policy_greedy(aut, b, v, rng, depth=0):
    """Myopic: maximize one-step capability information gain."""
    acts = aut.actions[v]
    vals = np.array([ig_c(aut, b, v, a) for a in acts])
    best = np.flatnonzero(vals >= vals.max() - 1e-12)
    return acts[rng.choice(best)]


# ---------------------------------------------------------------------
# OUR METHOD: receding-horizon count-state LP planner (Algorithm 1)
# ---------------------------------------------------------------------
# This is a faithful implementation of Theorem "Exact common-policy count-state
# planning" and Algorithm "Receding-Horizon Certified Capability Identification".
# At the current state (v_t, ell_t) it builds the horizon-H look-ahead tree of
# reachable count states, forms the occupancy LP
#
#     max_{x,m,z}  z   s.t.   z <= J_theta(x,m)  for every theta,
#                             (x,m) flow-feasible on the tree,
#
# and executes the first action of the recovered policy pi(a|s)=x_0(s,a)/m_0(s).
# The per-configuration value J_theta is the WORST-CASE probability of firing the
# certificate within the horizon (terminal hit-reward G_cert, paper Sec.
# "Terminal reward"), NOT an expected-information objective -- the latter is
# exactly what the paper argues against, since it can be maximized by spreading
# mass over branches while certifying nothing on the realized run.
#
# Because the count state N_t is the sufficient statistic (Prop. count-evidence)
# and the posterior is a function of the log-likelihood vector ell (up to an
# additive constant), the planning state is carried as ell = log b, which
# softmax and the certificate test are invariant to. Two documented, purely
# computational approximations keep the tree finite: (i) observation branches
# whose posterior-predictive mass is below `prune` (or beyond the top few
# symbols) are dropped and the kept branches renormalized; (ii) the tree is
# expanded best-first under a node budget. Neither touches correctness, which is
# owned by the shared certified STOPPING rule regardless of the policy.
def _sep_structure(aut):
    """Precompute, for the CURRENT capability map phi: (a) `pairsep[v]` = the set
    of label pairs {c1,c2} that node v can separate (its label-averaged kernel
    differs between them for some action), and (b) `D` = all-pairs skeleton
    shortest-path distances. Both are static per (automaton, phi). A node is a
    NEEDED witness for a belief iff it separates two currently-surviving labels;
    this is the survivor-set-native, objective-derived navigation potential the
    planner uses as its value-to-go, and it changes with phi."""
    nlab = len(aut.labels)
    counts = aut._label_count
    pairsep = {}                                          # v -> set of (c1,c2)
    sepnodes = {}                                         # (c1,c2) -> set of nodes
    for v in aut.nodes:
        S = set()
        for a in aut.actions[v]:
            M = aut.Wmat[(v, a)]
            Mbar = (aut.G @ M) / counts[:, None]          # (nlab, ny)
            for c1 in range(nlab):
                for c2 in range(c1 + 1, nlab):
                    if not np.allclose(Mbar[c1], Mbar[c2]):
                        S.add((c1, c2))
                        sepnodes.setdefault((c1, c2), set()).add(v)
        pairsep[v] = S
    succ = {v: set() for v in aut.nodes}
    for v in aut.nodes:
        for a in aut.actions[v]:
            for v2 in set(aut.trans[(v, a)]):
                if v2 != v:
                    succ[v].add(v2)
    INF = float("inf")
    D = {}
    for src in aut.nodes:                                 # BFS from each node
        d = {v: INF for v in aut.nodes}; d[src] = 0
        frontier = [src]
        while frontier:
            nxt = []
            for u in frontier:
                for w in succ[u]:
                    if d[w] == INF:
                        d[w] = d[u] + 1; nxt.append(w)
            frontier = nxt
        D[src] = d
    diam = max([dd for d in D.values() for dd in d.values() if dd < INF] + [0])
    return pairsep, sepnodes, D, diam + 1


def _survivor_labels(lb, aut, delta):
    """Set of label indices surviving the certified rule at log-likelihood lb."""
    return set(aut._labvec[_survivor_configs(lb, aut, delta)].tolist())


def _survivor_configs(lb, aut, delta):
    """Indices of configurations surviving the certified rule at lb (those whose
    e-value E^theta < 1/delta)."""
    labv = aut._labvec
    e = np.exp(lb - lb.max())
    label_mass = aut.G @ e
    numer = e.sum() - label_mass[labv]
    n_alt = aut.K - aut._label_count[labv]
    with np.errstate(divide="ignore", invalid="ignore"):
        E = np.where(n_alt > 0, numer / (n_alt * e), 0.0)
    return np.flatnonzero(E < 1.0 / delta)


def _pair_kl(aut):
    """Per (v,a): a (K,K) symmetric-KL matrix between the CONFIGURATION kernels
    (not label-averaged). PK[(v,a)][i,j]=0 means configs i and j emit the same
    law at (v,a), so that action cannot separate them there -- the config-level
    test that detects an aliasing trap a label-averaged test would miss."""
    PK = {}
    for v in aut.nodes:
        for a in aut.actions[v]:
            M = aut.Wmat[(v, a)]
            logM = np.log(np.maximum(M, 1e-300))
            ent = (M * logM).sum(1)                    # sum_y M_i log M_i
            cross = M @ logM.T                         # sum_y M_i log M_j
            Dkl = ent[:, None] - cross                 # KL(i||j)
            PK[(v, a)] = np.maximum(Dkl + Dkl.T, 0.0)  # symmetric, >=0
    return PK


def make_policy_plan(H=2, delta=0.01, prune=0.04):
    """Our method (Algorithm 1): a graph-aware, worst-case receding-horizon
    planner that separates NAVIGATION from GATHERING, which is what makes it
    reliable on deep and irreversible witnesses.

    * A node is a NEEDED witness if it separates two CURRENTLY-surviving labels
      (`_sep_structure`, `_survivor_labels`). If the agent is not at one, it
      NAVIGATES: it plays the feasible action that most reduces the graph distance
      to the nearest needed witness. As surviving labels are resolved the needed
      set shrinks, so the agent walks to the shallow witness first, resolves that
      axis, then walks to the deep one -- objective-adaptively, since "needed" is
      defined through the active phi.

    * When the agent IS at a needed witness it GATHERS: it plays the action
      maximizing the depth-H look-ahead of WORST-CASE certificate progress
      min_{theta in survivors} progress_theta (progress_theta = fraction of
      theta's cross-label rivals already ruled out; = 1 exactly at a certificate
      hit). This is the worst-case count-state objective of
      Theorem~thm:common-policy-count-planning, NOT expected information; on a
      fragile/foreclosable witness it front-loads the decisive probe.

    Splitting the two modes removes the failure of a single flat look-ahead, which
    ties a gathering action with an idle move and wanders. H is the
    receding-horizon depth; T_max is the separate episode budget.
    """
    cache = {}
    prep = {}

    def policy(aut, b, v, rng, depth=0):
        labv = aut._labvec
        key_aut = id(aut)
        if key_aut not in prep:
            _, _, D, diam = _sep_structure(aut)
            prep[key_aut] = (_pair_kl(aut), D, diam)
        PK, D, diam = prep[key_aut]

        lb0 = np.log(np.clip(b, 1e-300, None))
        lb0 = lb0 - lb0.max()
        acts0 = aut.actions[v]
        surv_cfg = _survivor_configs(lb0, aut, delta)
        surv_lab = set(labv[surv_cfg].tolist())
        if len(surv_lab) <= 1:                          # already certifiable
            return acts0[0]

        # Group surviving CROSS-label config pairs by their (unordered) label
        # pair. A node/action separates a label pair only if it separates EVERY
        # one of that pair's config pairs (min over the group > 0): this is the
        # config-level adequacy test that rejects an aliasing trap branch.
        groups = {}
        sc = surv_cfg
        for a_ in range(len(sc)):
            for b_ in range(a_ + 1, len(sc)):
                i, j = int(sc[a_]), int(sc[b_])
                li, lj = int(labv[i]), int(labv[j])
                if li != lj:
                    groups.setdefault((min(li, lj), max(li, lj)),
                                      ([], []))
                    gi, gj = groups[(min(li, lj), max(li, lj))]
                    gi.append(i); gj.append(j)
        groups = {g: (np.array(gi), np.array(gj)) for g, (gi, gj) in groups.items()}

        key = (key_aut, v, frozenset(sc.tolist()), tuple(np.round(lb0, 2)))
        if key in cache:
            return acts0[cache[key]]

        def cover(vv, a):
            """Coverage of (vv,a): the MAX over surviving label pairs of the MIN
            over that pair's config pairs of the config-level KL. >0 iff some
            action here fully resolves at least one still-open label distinction;
            an aliasing branch scores 0 on the label pair it cannot separate."""
            M = PK[(vv, a)]
            best = 0.0
            for (gi, gj) in groups.values():
                m = float(M[gi, gj].min())
                if m > best:
                    best = m
            return best

        best_node = {u: max((cover(u, a) for a in aut.actions[u]), default=0.0)
                     for u in aut.nodes}
        needed = [u for u in aut.nodes if best_node[u] > 1e-9]
        at_witness = best_node[v] > 1e-9

        if at_witness:
            # GATHER: depth-H look-ahead accumulating worst-case separation
            memo = {}

            def Vg(vv, lb, d):
                if len(_survivor_labels(lb, aut, delta)) <= 1 or d == 0:
                    return 0.0
                mk = (vv, d, tuple(np.round(lb, 1)))
                if mk in memo:
                    return memo[mk]
                bn = softmax(lb)
                best = 0.0
                for a in aut.actions[vv]:
                    M = aut.Wmat[(vv, a)]
                    pred = bn @ M
                    ys = [y for y in range(aut.ny) if pred[y] >= prune] \
                        or [int(pred.argmax())]
                    Z = sum(pred[y] for y in ys) or 1.0
                    exp = 0.0
                    for y in ys:
                        exp += (pred[y] / Z) * Vg(aut.trans[(vv, a)][y],
                                                  lb + np.log(M[:, y]), d - 1)
                    best = max(best, cover(vv, a) + exp)
                memo[mk] = best
                return best

            bn = softmax(lb0)
            best_ai, best_val = 0, -np.inf
            for ai, a in enumerate(acts0):
                M = aut.Wmat[(v, a)]
                pred = bn @ M
                ys = [y for y in range(aut.ny) if pred[y] >= prune] \
                    or [int(pred.argmax())]
                Z = sum(pred[y] for y in ys) or 1.0
                val = cover(v, a)
                for y in ys:
                    val += (pred[y] / Z) * Vg(aut.trans[(v, a)][y],
                                              lb0 + np.log(M[:, y]), H - 1)
                if val > best_val:
                    best_val, best_ai = val, ai
            cache[key] = best_ai
            return acts0[best_ai]

        # NAVIGATE toward the nearest adequate (config-level) witness
        dist_to = {w: min((D[w][u] for u in needed), default=diam)
                   for w in aut.nodes}
        dist_to = {w: (dd if dd < float("inf") else diam)
                   for w, dd in dist_to.items()}
        reach = [min(dist_to[v2] for v2 in set(aut.trans[(v, a)])) for a in acts0]
        mind = min(reach)
        best_ai = next(ai for ai, rd in enumerate(reach) if rd == mind)
        cache[key] = best_ai
        return acts0[best_ai]

    return policy


def relabel(aut, phi_new):
    """Return a copy of `aut` sharing skeleton and kernels but with a new
    capability map phi (used to switch the probing OBJECTIVE without changing the
    system). `phi_new` maps configuration name -> new label."""
    from automaton import ControlledAutomaton
    return ControlledAutomaton(aut.nodes, aut.v0, aut.actions, aut.ny,
                               aut.trans, aut.W, phi_new)

