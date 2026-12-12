# AAAI 2027 experiment supplement

This directory includes three experiments in the submitted paper.  
Run every command from this directory with Python 3.10+ and the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

The reproducibility setting is `DELTA=0.05`, `TMAX=160`, 16 latent configurations, 100 independent episodes per configuration, and seed `424242`. 

Files in the directory:
`automaton.py` defines the generic ControlledAutomaton object: it stores states, feasible actions, transitions, observation kernels, labels, and samples interactions.
`cyber_automaton.py` uses that generic object to construct the paper’s concrete 16-profile cyber-defense topologies and their observation kernels.
`run_kcdeep.py` provides the shared episode evaluator used by all experiment drivers and runs the objective-directed KC-deep study, including the Figure 1 probe-type composition.
`methods.py` computes beliefs and label information, implements the certified/posterior stopping rules, relabels objectives, and contains the proposed graph-aware planner (Algorithm 1).
`baselines.py` implements the six paper comparators: ALINE, Track-and-Stop, Sticky-TaS, Inside-Out SMC²-style, Bayes-AFD, and rho-POMCP.

Note: The submitted paper currently says $\delta=0.1$; this should be corrected to $\delta=0.05$ unless all reported experiments are rerun.

## Experiment 1: headline topology comparison (Table 1)

The paper columns are `KC-short`, `KC-deep`, `KC-foreclose`, `KC-safe-risky`, and `KC-grid-sparse`, under the four-label `cleanup+decoy` objective. The following reruns the complete Table 1 benchmark---the proposed method and every listed comparator---over those five columns with 100 episodes per configuration:

```bash
python run_topology_headline.py --balanced --objective cleanup+decoy --timeout 600
```

To rerun only one row (for example, the proposed method), specify `--method`:

```bash
python run_topology_headline.py --balanced --objective cleanup+decoy --method CERT-plan --topology KC-short --topology KC-deep --topology KC-foreclose --topology KC-safe-risky --topology KC-grid-sparse --timeout 600
```

Repeat the command with one of `ALINE`, `StickyTaS`, `TrackAndStop`, `SMC2`, `BayesAFD`, `rhoPOMCP`, or `random`.  In this supplement, `SMC2` is the paper's practical nested rollout adaptation with 3 outer particles, 2 inner trajectories, and horizon 2. Results append to `results_topology_balanced.csv`; its `objective`, method, and compute tags are cache keys.  `--replace` replaces a matching row; `--force` reruns and appends a newer row.  `--rho-n-sim` and `--rho-depth` control the expensive comparator budget.

## Experiment 2: objective-directed probing (Figure 1 and Table 2)

To reproduce the complete Table 2 study and Figure 1 probe composition, run:

```bash
python run_kcdeep.py
```

Alternatively, use the headline driver to rerun an individual method--objective cell on reversible `KC-deep`:

```bash
python run_topology_headline.py --balanced --topology KC-deep --objective cleanup+decoy --method CERT-plan --timeout 600
python run_topology_headline.py --balanced --topology KC-deep --objective decoy --method CERT-plan --timeout 600
python run_topology_headline.py --balanced --topology KC-deep --objective cleanup --method CERT-plan --timeout 600
```

Repeat for the Table 2 comparators (`ALINE`, `TrackAndStop`, `SMC2`, and `BayesAFD`).  The saved CSV contains accuracy, coverage, correct-given-declaration, and mean declaration time.  Run `python run_kcdeep.py` to generate the objective-directed CSV and probe-composition output.

## Experiment 3: certified versus posterior stopping (Table 3)

```bash
python run_topology_suite.py D --topology KC-safe-risky --objective edr+cleanup
```

This runs 100 episodes for each configuration, compares `certified` with `belief-label`, and saves aggregate and per-configuration results in `results_topology_suite_stopping_v3.csv` and `results_topology_suite_stopping_per_config_v3.csv`.  The sweep values are controlled by `D_DELTAS` in `run_topology_suite.py`.

## Reported-result snapshots

`reported_tables.tex` is an exact snapshot of Tables 1--3 in the submitted PDF. The included `results_topology_balanced.csv`, `results_topology_suite_stopping_v3.csv`, and `results_topology_suite_stopping_per_config_v3.csv` preserve the available run records. Fresh results are stochastic and should be similar rather than byte-identical. Do not mix rows with different `objective` compute tags.

## Optional settings

`PAPER_TOPOLOGIES` in `cyber_automaton.py` contains only the five Table 1 structures. `capability_objectives.py` exposes the paper objectives and their component capabilities.
