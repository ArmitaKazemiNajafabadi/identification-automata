"""Larger, domain-grounded controlled automata for the red-agent application.

Design (see paper Sec. 'Controlled Probabilistic Identification Automata'):

Nodes are ACCESS/KNOWLEDGE states along a prerequisite kill chain; a deep node
is reachable only after its predecessors are established. All configurations
share the skeleton (V, A, f); a configuration (a DEFENSE PROFILE) changes only
the observation kernels W_theta(y|v,a). The config's effect on *dynamics* is
mediated entirely through the observed symbol: e.g. a reimage/cleanup defense
raises the probability of the RESET symbol, and f(v, a, RESET) = EXTERNAL is a
deterministic transition shared by all configs -- so an irreversible,
evidence-foreclosing reset is expressed without violating the shared skeleton.

Observation alphabet (8 symbols):
    SUCCESS  action advanced access
    SILENT   normal / no observable effect
    BLOCKED  policy or firewall denied the action
    ALERT    a defensive alarm fired (no reset)
    TIMEOUT  no response / host down / segmented
    DECOY    interacted with a honeytoken / canary
    ARTIFACT found a defensive artifact (e.g. EDR agent)
    RESET    session killed and host reimaged  -> back to EXTERNAL

Probing actions:
    enum      host enumeration        (witnesses edr, decoy)
    scannet   network scan            (witnesses ids, decoy)
    adv_s     stealthy advance        (SUCCESS -> next stage)
    adv_n     noisy advance           (SUCCESS -> next stage; louder)
    tamper    trip a monitored file   (witnesses CLEANUP via RESET; at PRIV)
    retreat   step back one stage      (reversibility / witness hub)
    exfil     egress attempt          (witnesses firewall family; at OBJECTIVE)
    enter_A / enter_B / scan_A / scan_B  (subnet branch for the lattice)
"""
from __future__ import annotations

import numpy as np

from automaton import ControlledAutomaton

# observation alphabet ------------------------------------------------
SYMBOLS = ["SUCCESS", "SILENT", "BLOCKED", "ALERT", "TIMEOUT",
           "DECOY", "ARTIFACT", "RESET"]
SI = {s: i for i, s in enumerate(SYMBOLS)}
NY = len(SYMBOLS)
RESET = SI["RESET"]
SUCCESS = SI["SUCCESS"]


def kern(weights, floor=0.2):
    """Build a normalized kernel row from {symbol_name: weight}, with a floor on
    every symbol so support is common and KL terms are finite."""
    a = np.full(NY, floor, dtype=float)
    for s, w in weights.items():
        a[SI[s]] += w
    return a / a.sum()


# =====================================================================
# Kill chain:  identify whether CLEANUP (reimage) is active
# =====================================================================
def _chain_kernel(atype, feats):
    """Return the kernel row for an action type under a defense profile.
    feats: dict with edr, ids, decoy, cleanup in {0,1}."""
    edr, ids, dec, cln = feats["edr"], feats["ids"], feats["decoy"], feats["cleanup"]
    if atype == "enum":
        w = {"SILENT": 6, "ARTIFACT": 1}
        if edr: w["ARTIFACT"] = w.get("ARTIFACT", 0) + 3; w["ALERT"] = 1
        if dec: w["DECOY"] = 2
        return kern(w)
    if atype == "scannet":
        w = {"SILENT": 3, "TIMEOUT": 2}
        if ids: w["BLOCKED"] = 3; w["ALERT"] = 2
        if dec: w["DECOY"] = w.get("DECOY", 0) + 2
        return kern(w)
    if atype == "adv_s":
        w = {"SUCCESS": 6, "SILENT": 2, "BLOCKED": 1}
        if edr: w["ALERT"] = 1
        if ids: w["BLOCKED"] += 1
        return kern(w)
    if atype == "adv_n":
        w = {"SUCCESS": 4, "ALERT": 3}
        if edr: w["ALERT"] += 2
        return kern(w)
    if atype == "tamper":
        # THE cleanup witness (non-destructive): a reimage/cleanup timer leaves a
        # visible ARTIFACT; a clean host stays SILENT. edr adds background ALERTs.
        w = {"SILENT": 6, "ARTIFACT": 1}
        if cln: w = {"ARTIFACT": 8, "SILENT": 2}
        if edr: w["ALERT"] = w.get("ALERT", 0) + 2
        return kern(w)
    if atype == "retreat":
        return kern({"SILENT": 20})   # deterministic-ish, uninformative
    raise ValueError(atype)


def build_killchain(depth=7, priv_stage=4,
                    features=("edr", "ids", "decoy", "cleanup"),
                    reversible=True, foreclose=False, reset_w=1.5):
    """Linear prerequisite chain of `depth` access stages.

    K = 2^len(features) configurations (all binary combinations). The capability
    is CLEANUP, so phi collapses the 2^(len-1) configs sharing each cleanup
    value: many differently-featured configs alias to the same label. The only
    cleanup witness is `tamper`, available at the deep PRIV stage -- so a myopic
    policy that scores only capability information gain gets no signal until it
    has climbed there, while a navigation planner drives to it.

    If reversible, a `retreat` action provides a witness hub (Prop. hub).

    If `foreclose`, the deep cleanup witness is FRAGILE and its loss is
    IRREVERSIBLE (Def. foreclosure): every `tamper` at PRIV emits the RESET symbol
    with weight `reset_w`, and RESET deterministically sends the session to a new
    absorbing LOCK node (host reimaged; the session is killed) whose only action
    is uninformative. RESET is emitted with the SAME probability under every
    configuration, so it is pure foreclosure and carries no capability
    information; the agent therefore has only a limited, random window of tampers
    to extract the cleanup evidence before the witness is gone forever. A planner
    that front-loads the fragile deep witness keeps a positive completion rate,
    whereas a policy that dawdles on the shallow axis (or a belief-space planner
    that values a branch by its rollout-averaged information) is locked out with
    insufficient evidence. This is the irreversible branch on which our worst-case
    objective is expected to beat belief-space planning.
    """
    import itertools
    combos = list(itertools.product([0, 1], repeat=len(features)))
    thetas = {}
    phi = {}
    for c in combos:
        feats = dict(zip(features, c))
        for k in ("edr", "ids", "decoy", "cleanup"):
            feats.setdefault(k, 0)
        name = "".join(f"{k[0]}{feats[k]}" for k in ("edr", "ids", "decoy", "cleanup"))
        thetas[name] = feats
        # 4-way capability label: the (cleanup, decoy) pair. cleanup is
        # witnessed deep (tamper at PRIV); decoy is witnessed shallow
        # (enum/scannet DECOY symbol), so identifying phi needs evidence on
        # BOTH a deep and a shallow axis. edr/ids remain aliased nuisances.
        cln = "cleanup" if feats["cleanup"] else "noclean"
        dec = "decoy" if feats["decoy"] else "nodecoy"
        phi[name] = f"{cln}-{dec}"

    nodes = list(range(depth))
    v0 = 0
    actions = {}
    for s in nodes:
        acts = ["enum"]
        if s >= 1:
            acts.append("scannet")
        if s < depth - 1:
            acts += ["adv_s", "adv_n"]
        if s == priv_stage:
            acts.append("tamper")
        if reversible and s >= 1:
            acts.append("retreat")
        actions[s] = acts

    # transitions: deterministic in the observed symbol
    trans = {}
    for s in nodes:
        succ = min(s + 1, depth - 1)
        prev = max(s - 1, 0)
        for a in actions[s]:
            dest = [s] * NY
            if a in ("adv_s", "adv_n"):
                dest[SUCCESS] = succ             # advance on success
            if a == "retreat":
                dest = [prev] * NY               # always step back
            trans[(s, a)] = dest

    atype = {"enum": "enum", "scannet": "scannet", "adv_s": "adv_s",
             "adv_n": "adv_n", "tamper": "tamper", "retreat": "retreat"}
    W = {}
    for name, feats in thetas.items():
        W[name] = {}
        for s in nodes:
            for a in actions[s]:
                W[name][(s, a)] = _chain_kernel(atype[a], feats)

    if foreclose:
        # add an absorbing LOCK node; tampering may reimage the host (RESET) and
        # foreclose the cleanup witness irreversibly.
        lock = depth
        nodes.append(lock)
        actions[lock] = ["wait"]
        trans[(lock, "wait")] = [lock] * NY               # absorbing
        # RESET at PRIV/tamper jumps to LOCK
        dest = list(trans[(priv_stage, "tamper")])
        dest[RESET] = lock
        trans[(priv_stage, "tamper")] = dest
        for name, feats in thetas.items():
            edr, cln = feats["edr"], feats["cleanup"]
            w = {"ARTIFACT": 8, "SILENT": 2} if cln else {"SILENT": 6, "ARTIFACT": 1}
            if edr:
                w["ALERT"] = w.get("ALERT", 0) + 2
            w["RESET"] = reset_w                           # config-independent
            W[name][(priv_stage, "tamper")] = kern(w)
            W[name][(lock, "wait")] = kern({})            # flat, uninformative

    aut = ControlledAutomaton(nodes, v0, actions, NY, trans, W, phi)
    aut.profile_features = {name: dict(feats) for name, feats in thetas.items()}
    return aut


# =====================================================================
# Standard-action safe/risky route: same 16 profiles, different graph
# =====================================================================
def _risky_tamper_kernel(feats):
    """A tempting deep probe: decisive for EDR-free hosts, cleanup-blind when
    EDR is active.  It uses the same response alphabet as KC-deep."""
    if feats["edr"]:
        return kern({"ALERT": 6, "SILENT": 2})
    return kern({"ARTIFACT": 12} if feats["cleanup"] else {"SILENT": 12})


def build_safe_risky_killchain(priv_stage=4, reversible=False):
    """Two deep routes with the standard KC-deep profile and action vocabulary.

    adv_s enters the safe route, whose tamper probe distinguishes cleanup for
    every profile. adv_n enters the tempting route, whose tamper probe is very
    informative when EDR is absent but cannot distinguish cleanup when EDR is
    present. In the irreversible version, selecting one route forecloses the
    other; with reversible=True, retreat returns to the fork. This creates a
    genuine worst-case versus average-information trade-off while retaining all
    16 defense profiles and four (cleanup, decoy) labels.
    """
    import itertools

    combos = list(itertools.product([0, 1], repeat=4))
    thetas, phi = {}, {}
    for combo in combos:
        feats = dict(zip(("edr", "ids", "decoy", "cleanup"), combo))
        name = "".join(f"{k[0]}{feats[k]}" for k in
                       ("edr", "ids", "decoy", "cleanup"))
        thetas[name] = feats
        phi[name] = (
            ("cleanup" if feats["cleanup"] else "noclean") + "-" +
            ("decoy" if feats["decoy"] else "nodecoy")
        )

    fork, safe, risky = priv_stage, priv_stage + 1, priv_stage + 2
    nodes = list(range(priv_stage + 3))
    actions = {}
    for node in range(priv_stage):
        actions[node] = ["enum", "adv_s", "adv_n"]
        if node >= 1:
            actions[node] += ["scannet", "retreat"]
    actions[fork] = ["enum", "scannet", "adv_s", "adv_n"]
    actions[safe] = ["enum", "scannet", "tamper"]
    actions[risky] = ["enum", "scannet", "tamper"]
    if reversible:
        actions[safe].append("retreat")
        actions[risky].append("retreat")

    trans = {}
    for node, acts in actions.items():
        for action in acts:
            dest = [node] * NY
            if node < fork and action in ("adv_s", "adv_n"):
                dest[SUCCESS] = node + 1
            elif node == fork and action == "adv_s":
                dest = [safe] * NY
            elif node == fork and action == "adv_n":
                dest = [risky] * NY
            elif action == "retreat":
                dest = [fork] * NY if node in (safe, risky) else [node - 1] * NY
            trans[(node, action)] = dest

    W = {}
    for name, feats in thetas.items():
        W[name] = {}
        for node, acts in actions.items():
            for action in acts:
                if action == "tamper":
                    row = (_chain_kernel("tamper", feats) if node == safe
                           else _risky_tamper_kernel(feats))
                elif action == "retreat":
                    row = _chain_kernel("retreat", feats)
                else:
                    row = _chain_kernel(action, feats)
                W[name][(node, action)] = row
    aut = ControlledAutomaton(nodes, 0, actions, NY, trans, W, phi)
    aut.profile_features = {name: dict(feats) for name, feats in thetas.items()}
    return aut


# =====================================================================
# General non-chain 16-profile graph families
# =====================================================================
def _standard_profiles():
    """The shared 16-profile library used by every paper-comparable topology."""
    import itertools

    thetas, phi = {}, {}
    for bits in itertools.product([0, 1], repeat=4):
        feats = dict(zip(("edr", "ids", "decoy", "cleanup"), bits))
        name = "".join(
            f"{key[0]}{feats[key]}" for key in ("edr", "ids", "decoy", "cleanup")
        )
        thetas[name] = feats
        phi[name] = (
            ("cleanup" if feats["cleanup"] else "noclean") + "-" +
            ("decoy" if feats["decoy"] else "nodecoy")
        )
    return thetas, phi


def _localized_kernel(action, feats, active):
    """Use a normal KC kernel only at an evidence node; elsewhere make a probe
    uninformative. Movement retains its ordinary profile-dependent noise."""
    if action in ("adv_s", "adv_n", "retreat"):
        return _chain_kernel(action, feats)
    return _chain_kernel(action, feats) if active else kern({"SILENT": 20})


def build_grid_killchain(rows=3, cols=4, *, retreat=False,
                         enum_nodes=((0, 2),), scan_nodes=((1, 1),),
                         tamper_nodes=((2, 3),)):
    """A rectangular graph with two directed movement actions.

    adv_s moves east and adv_n moves south on SUCCESS. The three
    capability-relevant probes are distributed across the grid: enum, scannet,
    and tamper are informative only at their supplied witness nodes. This
    provides multiple routes but no free return unless retreat=True. Edit the
    dimensions or witness-node tuples to create sparse/dense graph instances.
    """
    if rows < 2 or cols < 2:
        raise ValueError("grid requires at least 2 rows and 2 columns")
    coords = [(r, c) for r in range(rows) for c in range(cols)]
    node_of = {coord: i for i, coord in enumerate(coords)}
    enum_nodes, scan_nodes, tamper_nodes = (
        set(enum_nodes), set(scan_nodes), set(tamper_nodes)
    )
    for witnesses in (enum_nodes, scan_nodes, tamper_nodes):
        if not witnesses.issubset(set(coords)):
            raise ValueError("a witness node lies outside the grid")

    nodes = list(range(rows * cols))
    actions, trans = {}, {}
    for r, c in coords:
        node = node_of[(r, c)]
        acts = ["enum"]
        if (r, c) in scan_nodes:
            acts.append("scannet")
        if (r, c) in tamper_nodes:
            acts.append("tamper")
        if c + 1 < cols:
            acts.append("adv_s")
        if r + 1 < rows:
            acts.append("adv_n")
        if retreat and (r > 0 or c > 0):
            acts.append("retreat")
        actions[node] = acts
        for action in acts:
            dest = [node] * NY
            if action == "adv_s":
                dest[SUCCESS] = node_of[(r, c + 1)]
            elif action == "adv_n":
                dest[SUCCESS] = node_of[(r + 1, c)]
            elif action == "retreat":
                prev = (r, c - 1) if c > 0 else (r - 1, c)
                dest = [node_of[prev]] * NY
            trans[(node, action)] = dest

    thetas, phi = _standard_profiles()
    W = {}
    for name, feats in thetas.items():
        W[name] = {}
        for r, c in coords:
            node = node_of[(r, c)]
            for action in actions[node]:
                active = (
                    (action == "enum" and (r, c) in enum_nodes) or
                    (action == "scannet" and (r, c) in scan_nodes) or
                    (action == "tamper" and (r, c) in tamper_nodes) or
                    action in ("adv_s", "adv_n", "retreat")
                )
                W[name][(node, action)] = _localized_kernel(action, feats, active)
    aut = ControlledAutomaton(nodes, node_of[(0, 0)], actions, NY, trans, W, phi)
    aut.profile_features = {name: dict(feats) for name, feats in thetas.items()}
    return aut


# Topologies used by Tables 1--3 of the submitted paper.  Every builder has
# the same 16 profiles, four labels, response alphabet, and action semantics.
PAPER_TOPOLOGIES = {
    "KC-deep": lambda: build_killchain(
        depth=7, priv_stage=4, reversible=True
    ),
    "KC-short": lambda: build_killchain(
        depth=5, priv_stage=3, reversible=True
    ),
    "KC-foreclose": lambda: build_killchain(
        depth=7, priv_stage=4, reversible=True, foreclose=True
    ),
    "KC-safe-risky": lambda: build_safe_risky_killchain(
        priv_stage=4, reversible=False
    ),
    "KC-grid-sparse": lambda: build_grid_killchain(
        rows=3, cols=4, retreat=False,
        enum_nodes=((0, 2),), scan_nodes=((1, 1),), tamper_nodes=((2, 3),),
    ),
}
