"""Search over graphic frames for balanced lower bounds B_d >= min total stretch.

For N = d+1 vertices we sample connected graphs with exactly 2d edges and girth >= 4
(random triangle-free process), compute B(U_G) = d + min total stretch excess exactly by
enumerating all d-subsets, keep the best few, and polish them with active-set SLSQP over
all frames (not only graphic ones). Output: results/small_d_graph_search.json
"""
import json, os, sys
import numpy as np, networkx as nx
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from bvs.extremal import SubsetCosts, polish_slsqp
from graph_frames import graph_frame


def random_triangle_free(N, m, rng):
    G = nx.empty_graph(N); pairs = [(u, v) for u in range(N) for v in range(u + 1, N)]
    rng.shuffle(pairs)
    for u, v in pairs:
        if G.number_of_edges() == m:
            break
        if not (set(G[u]) & set(G[v])):
            G.add_edge(u, v)
    return G if G.number_of_edges() == m and nx.is_connected(G) else None


def main():
    rng = np.random.default_rng(5); out = {}
    for d, samples in [(7, 1500), (8, 1500), (9, 600)]:
        N, m = d + 1, 2 * d; sc = SubsetCosts(2 * d, d)
        scored = []; seen = set()
        for _ in range(samples):
            G = random_triangle_free(N, m, rng)
            if G is None:
                continue
            h = nx.weisfeiler_lehman_graph_hash(G)
            if h in seen:
                continue
            seen.add(h)
            U, _ = graph_frame(G)
            scored.append((float(np.min(sc.costs(U))), U, sorted(G.edges())))
        scored.sort(key=lambda t: -t[0])
        top = scored[:5]
        res = dict(distinct_graphs=len(scored), best_graphic=top[0][0],
                   top_graphic=[t[0] for t in top])
        best, bestU, bestE = top[0]
        for v0, U, E in top:
            v, Up = polish_slsqp(U, sc, n_active=800, rounds=10, maxiter=300)
            print(f'd={d}: graphic {v0:.4f} -> polished {v:.4f}', flush=True)
            if v > best + 1e-9:
                best, bestU, bestE = v, Up, E
        res['polished_best'] = best; res['graph_edges'] = bestE
        np.save(f'results/extremal_U/graphsearch_d{d}.npy', bestU)
        out[d] = res
        print(f'd={d}: {len(scored)} distinct graphs, best graphic {top[0][0]:.4f}, certified B_{d} >= {best:.4f} (B/d^1.5={best/d**1.5:.3f})', flush=True)
    json.dump(out, open('results/small_d_graph_search.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
