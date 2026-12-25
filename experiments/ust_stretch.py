"""Average stretch of the uniform spanning tree on random 4-regular graphs.

By Theorem (unimodular frames)(b), every det^{2alpha} sampler on a graphic frame is the
uniform spanning tree, and its mean cost is (N-1) + total stretch excess.  This script
estimates E[stretch per edge] by Wilson's algorithm and compares it with a BFS tree and
with a min-stretch local search, to quantify Remark (power samplers)(d).
"""
import numpy as np, networkx as nx, json, sys

def wilson(G, rng):
    nodes = list(G.nodes()); root = nodes[rng.integers(len(nodes))]
    in_tree = {root}; nxt = {}
    nbrs = {v: list(G.neighbors(v)) for v in nodes}
    for v in nodes:
        u = v
        while u not in in_tree:
            nxt[u] = nbrs[u][rng.integers(len(nbrs[u]))]; u = nxt[u]
        u = v
        while u not in in_tree:
            in_tree.add(u); u = nxt[u]
    T = nx.Graph(); T.add_nodes_from(nodes)
    T.add_edges_from((v, nxt[v]) for v in nodes if v != root)
    return T

def mean_stretch(G, T):
    tot = 0
    dist = dict(nx.all_pairs_shortest_path_length(T)) if T.number_of_nodes() <= 1200 else None
    for u, v in G.edges():
        tot += dist[u][v]
    return tot / G.number_of_edges()

def main():
    rng = np.random.default_rng(0); out = {}
    for N in [50, 100, 200, 400, 800]:
        vals = []; bfs = []
        for t in range(4):
            G = nx.random_regular_graph(4, N, seed=int(rng.integers(1 << 30)))
            if not nx.is_connected(G): continue
            vals.append(mean_stretch(G, wilson(G, rng)))
            bfs.append(mean_stretch(G, nx.bfs_tree(G, 0).to_undirected()))
        out[N] = dict(ust=float(np.mean(vals)), bfs=float(np.mean(bfs)))
        print(N, 'UST mean stretch/edge %.2f   BFS tree %.2f   sqrt(N)=%.1f  log2 N=%.1f' % (
            out[N]['ust'], out[N]['bfs'], np.sqrt(N), np.log2(N)), flush=True)
    json.dump(out, open('results/ust_stretch.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
