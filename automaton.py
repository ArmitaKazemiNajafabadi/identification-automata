"""Controlled probabilistic identification automaton

A minimal, self-contained implementation of Definition 1. All configurations
share one skeleton (V, A, f); they differ only through observation kernels
W_theta(y | v, a). A capability map phi collapses configurations that share an
operational label.

Everything here is numpy-only and deterministic given a seeded rng.
"""
from __future__ import annotations

import numpy as np


class ControlledAutomaton:
    """Shared-skeleton controlled automaton with per-configuration kernels.

    Attributes
    ----------
    nodes      : list of node ids (ints)
    v0         : initial node
    actions    : dict node -> list of feasible action names A(v)
    ny         : size of the observation alphabet Y (symbols 0..ny-1)
    trans      : dict (v, a) -> list[y] = successor node f(v, a, y)
    W          : dict theta -> dict (v, a) -> np.ndarray shape (ny,)  (kernel row)
    phi        : dict theta -> capability label (hashable)
    thetas     : ordered list of configuration ids
    labels     : ordered list of distinct capability labels
    """

    def __init__(self, nodes, v0, actions, ny, trans, W, phi):
        self.nodes = list(nodes)
        self.v0 = v0
        self.actions = actions
        self.ny = ny
        self.trans = trans
        self.W = W
        self.phi = phi
        self.thetas = list(W.keys())
        self.labels = sorted({phi[t] for t in self.thetas}, key=str)
        self.K = len(self.thetas)
        # index helpers
        self.theta_idx = {t: i for i, t in enumerate(self.thetas)}
        self.label_idx = {c: i for i, c in enumerate(self.labels)}
        self._validate()
        self._prepare()

    def _prepare(self):
        """Precompute dense kernel matrices Wmat[(v,a)] of shape (K, ny) and the
        label-grouping matrix G of shape (n_labels, K) for vectorized inference.
        """
        self.Wmat = {}
        for v in self.nodes:
            for a in self.actions[v]:
                self.Wmat[(v, a)] = np.stack(
                    [self.W[t][(v, a)] for t in self.thetas])
        nlab = len(self.labels)
        self.G = np.zeros((nlab, self.K))
        for i, t in enumerate(self.thetas):
            self.G[self.label_idx[self.phi[t]], i] = 1.0
        self._labvec = self.label_vector()
        self._label_count = np.array(
            [int((self._labvec == c).sum()) for c in range(nlab)])

    def _validate(self):
        for t in self.thetas:
            for v in self.nodes:
                for a in self.actions[v]:
                    row = self.W[t][(v, a)]
                    assert row.shape == (self.ny,), (t, v, a, row.shape)
                    assert abs(row.sum() - 1.0) < 1e-9, (t, v, a, row.sum())
                    assert len(self.trans[(v, a)]) == self.ny

    # ---- dynamics -------------------------------------------------------
    def step(self, theta_star, v, a, rng):
        """Sample y ~ W_theta*(.|v,a); return (y, v')."""
        row = self.W[theta_star][(v, a)]
        y = int(rng.choice(self.ny, p=row))
        vp = self.trans[(v, a)][y]
        return y, vp

    def logrow(self, theta, v, a, y):
        return np.log(self.W[theta][(v, a)][y])

    # ---- label bookkeeping ---------------------------------------------
    def label_vector(self):
        """Array L where L[i] = label index of theta_i (for grouping)."""
        return np.array([self.label_idx[self.phi[t]] for t in self.thetas])
