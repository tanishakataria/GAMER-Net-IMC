import cv2
import numpy as np


def adaptive_pair_selection(descriptors, names, z=1.0, k_min=5, k_max=40, sim_floor=0.3):
    sim = descriptors @ descriptors.T
    n = len(names)
    np.fill_diagonal(sim, np.nan)
    chosen = set()
    for i in range(n):
        row = sim[i]
        valid = ~np.isnan(row)
        mu = float(np.nanmean(row))
        sd = float(np.nanstd(row))
        thr = max(sim_floor, mu + z * sd)
        order = [j for j in np.argsort(-np.where(valid, row, -np.inf)) if valid[j]][: max(0, min(k_max, n - 1))]
        for rank, j in enumerate(order):
            if rank < k_min or row[j] >= thr:
                chosen.add((min(i, j), max(i, j)))
    return [(names[i], names[j]) for i, j in sorted(chosen)]


def expand_pairs_two_hop(verified_pairs, descriptors, names, existing, top_m=3, min_degree=3):
    index = {n: i for i, n in enumerate(names)}
    neighbours = {n: set() for n in names}
    for a, b in verified_pairs:
        neighbours[a].add(b)
        neighbours[b].add(a)
    sim = descriptors @ descriptors.T
    existing = {tuple(sorted(p)) for p in existing}
    new_pairs = set()
    for name in names:
        if len(neighbours[name]) >= 1 and len(neighbours[name]) < min_degree + top_m:
            candidates = set()
            for nb in neighbours[name]:
                candidates |= neighbours[nb]
            candidates -= neighbours[name]
            candidates.discard(name)
            ranked = sorted(candidates, key=lambda c: -sim[index[name], index[c]])[:top_m]
            for c in ranked:
                pair = tuple(sorted((name, c)))
                if pair not in existing:
                    new_pairs.add(pair)
    return sorted(new_pairs)


def ransac_with_model(k0, k1, threshold_px, confidence=0.9999, max_iters=10000):
    if len(k0) < 8:
        return np.zeros(len(k0), dtype=bool), None
    methods = [getattr(cv2, "USAC_MAGSAC", None), cv2.FM_RANSAC]
    for method in methods:
        if method is None:
            continue
        try:
            F, mask = cv2.findFundamentalMat(
                k0.astype(np.float64), k1.astype(np.float64), method, threshold_px, confidence, max_iters
            )
        except cv2.error:
            continue
        if F is None or mask is None or F.shape != (3, 3):
            continue
        return mask.ravel().astype(bool), F
    return np.zeros(len(k0), dtype=bool), None


def sampson_error(F, x0, x1):
    ones = np.ones((len(x0), 1))
    p0 = np.hstack([x0, ones])
    p1 = np.hstack([x1, ones])
    Fp0 = p0 @ F.T
    Ftp1 = p1 @ F
    num = np.sum(p1 * Fp0, axis=1) ** 2
    den = Fp0[:, 0] ** 2 + Fp0[:, 1] ** 2 + Ftp1[:, 0] ** 2 + Ftp1[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def geometry_aware_filter(k0, k1, scores, size0, size1, kappa=0.0015, min_px=1.0, score_min=0.0):
    n_raw = len(k0)
    if score_min > 0 and len(scores) == n_raw:
        keep = scores >= score_min
        k0, k1 = k0[keep], k1[keep]
    threshold = max(min_px, kappa * max(max(size0), max(size1)))
    mask, F = ransac_with_model(k0, k1, threshold)
    k0, k1 = k0[mask], k1[mask]
    return k0, k1, F, {
        "n_raw": n_raw,
        "n_inliers": int(len(k0)),
        "ratio": float(len(k0) / max(n_raw, 1)),
        "threshold_px": float(threshold),
    }


def _oriented_map(edges, a, b):
    if (a, b) in edges:
        m = edges[(a, b)]
        return dict(zip(m[:, 0].tolist(), m[:, 1].tolist()))
    if (b, a) in edges:
        m = edges[(b, a)]
        return dict(zip(m[:, 1].tolist(), m[:, 0].tolist()))
    return {}


def cycle_consistency_scores(edges, keypoints, fundamentals, threshold_px=2.0, min_composed=8):
    adjacency = {}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    scores = {}
    for (a, c), direct in edges.items():
        F = fundamentals.get((a, c))
        common = (adjacency.get(a, set()) & adjacency.get(c, set())) - {a, c}
        best, n_triplets = None, 0
        for b in common:
            map_ab = _oriented_map(edges, a, b)
            map_bc = _oriented_map(edges, b, c)
            composed = [(ia, map_bc[ib]) for ia, ib in map_ab.items() if ib in map_bc]
            if len(composed) < min_composed:
                continue
            n_triplets += 1
            composed = np.asarray(composed)
            direct_map = _oriented_map(edges, a, c)
            exact = np.array([direct_map.get(int(ia)) == int(ic) for ia, ic in composed])
            if F is not None:
                x0 = keypoints[a][composed[:, 0]]
                x1 = keypoints[c][composed[:, 1]]
                geo = sampson_error(F, x0, x1) < threshold_px
                support = float(np.mean(exact | geo))
            else:
                support = float(np.mean(exact))
            best = support if best is None else max(best, support)
        scores[(a, c)] = {"score": best, "triplets": n_triplets}
    return scores


def edge_weights(edges_n_inliers, cycle=None, tau=0.25, no_evidence_factor=0.7, use_cycle=True):
    weights, removed = {}, []
    for pair, n_inl in edges_n_inliers.items():
        w = float(np.log1p(n_inl))
        if use_cycle and cycle is not None:
            info = cycle.get(pair, {"score": None, "triplets": 0})
            if info["score"] is None:
                w *= no_evidence_factor
            elif info["score"] < tau:
                removed.append(pair)
                continue
            else:
                w *= info["score"]
        weights[pair] = w
    return weights, removed


def cluster_scenes(names, weights, resolution=1.0, min_cluster=3, seed=0, prune_quantile=0.0, min_strength=0.0):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(names)
    values = np.array(list(weights.values())) if weights else np.array([])
    cut = float(np.quantile(values, prune_quantile)) if len(values) and prune_quantile > 0 else 0.0
    for (a, b), w in weights.items():
        if w > cut:
            G.add_edge(a, b, weight=w)
    communities = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    clusters = []
    for community in sorted(communities, key=len, reverse=True):
        members = set(community)
        if min_strength > 0:
            for _ in range(3):
                weak = {n for n in members if sum(d["weight"] for _, v, d in G.edges(n, data=True) if v in members) < min_strength}
                if not weak:
                    break
                members -= weak
        if len(members) >= min_cluster:
            clusters.append(sorted(members))
    clustered = {n for c in clusters for n in c}
    outliers = [n for n in names if n not in clustered]
    return clusters, outliers


def merge_cluster_predictions(per_cluster_models, names, models_to_predictions, min_images=3):
    merged = {n: None for n in names}
    offset = 0
    for members, models in per_cluster_models:
        preds = models_to_predictions(models, members, min_images=min_images)
        local_ids = sorted({p["cluster"] for p in preds.values() if p is not None})
        remap = {old: offset + i for i, old in enumerate(local_ids)}
        for n, p in preds.items():
            if p is not None:
                merged[n] = {**p, "cluster": remap[p["cluster"]]}
        offset += len(local_ids)
    return merged
