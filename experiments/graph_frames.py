"""Graphic frames: square row selection = low-stretch spanning trees.

For a connected graph G (N vertices, m edges) let X be the signed incidence
matrix with one vertex column removed and U_G = X (X^T X)^{-1/2} (a Parseval
frame with n = m rows in dimension d = N - 1).  Claim S1:
  * U_J is invertible iff the edge set J is a spanning tree T;
  * ||U_T^{-1}||_F^2 = st_T(G) = sum_{uv in E} dist_T(u, v)  (total stretch);
  * det(U_T)^2 = 1/tau(G) (volume sampling = uniform spanning tree).
This script verifies S1 by exhaustive enumeration on small graphs and reports
B(U_G) = min_T st_T(G) against the general bounds.
"""
import itertools
import json
import os
import sys

import networkx as nx
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bvs import objectives as ob  # noqa: E402


def graph_frame(G):
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    E = list(G.edges())
    X = np.zeros((len(E), len(nodes)))
    for e, (u, v) in enumerate(E):
        X[e, idx[u]] = 1.0
        X[e, idx[v]] = -1.0
    X = X[:, 1:]
    L = X.T @ X
    w, V = np.linalg.eigh(L)
    U = X @ (V / np.sqrt(w)) @ V.T
    return U, E


def stretch(G, E, T_edges):
    T = nx.Graph()
    T.add_nodes_from(G.nodes())
    T.add_edges_from(T_edges)
    dist = dict(nx.all_pairs_shortest_path_length(T))
    return sum(dist[u][v] for (u, v) in E)


def check(name, G, max_subsets=2_000_000):
    U, E = graph_frame(G)
    n, d = U.shape
    tau = round(np.exp(np.linalg.slogdet((lambda X: X.T @ X)(
        np.array([[1.0 if v == a else (-1.0 if v == b else 0.0) for v in list(G.nodes())[1:]]
                  for (a, b) in E])))[1]))
    from math import comb
    assert comb(n, d) <= max_subsets
    best = np.inf
    worst_rel = 0.0
    n_trees = 0
    vs_num = 0.0
    for J in itertools.combinations(range(n), d):
        Jl = list(J)
        det2 = np.linalg.det(U[Jl]) ** 2
        Tg = nx.Graph([E[j] for j in J])
        is_tree = Tg.number_of_edges() == d and nx.is_connected(Tg) and Tg.number_of_nodes() == d + 1
        if det2 > 1e-10:
            assert is_tree, "invertible but not a spanning tree"
            n_trees += 1
            c = ob.inv_frob2(U, J)
            st = stretch(G, E, [E[j] for j in J])
            worst_rel = max(worst_rel, abs(c - st) / st)
            worst_rel = max(worst_rel, abs(det2 * tau - 1.0))
            best = min(best, c)
            vs_num += det2 * c
        else:
            assert not is_tree, "spanning tree but singular"
    girth = nx.girth(G) if hasattr(nx, "girth") else None
    out = dict(graph=name, N=G.number_of_nodes(), m=n, d=d, p=n - d, trees=n_trees, tau=tau,
               max_rel_err=worst_rel, B=best, B_over_d_n_minus_d_plus_1=best / (d * (n - d + 1)),
               VS_mean=vs_num, VS_bound=d * (n - d + 1), girth=girth,
               girth_lower=(d + (n - d) * (girth - 1)) if girth else None)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    graphs = [("K4", nx.complete_graph(4)), ("K5", nx.complete_graph(5)),
              ("C8", nx.cycle_graph(8)), ("K33", nx.complete_bipartite_graph(3, 3)),
              ("Petersen", nx.petersen_graph()), ("grid3x3", nx.grid_2d_graph(3, 3)),
              ("cube Q3", nx.hypercube_graph(3)), ("K6", nx.complete_graph(6)),
              ("wheel7", nx.wheel_graph(7))]
    res = [check(nm, G) for nm, G in graphs]
    os.makedirs("results", exist_ok=True)
    with open("results/graph_frames.json", "w") as f:
        json.dump(res, f, indent=1)
