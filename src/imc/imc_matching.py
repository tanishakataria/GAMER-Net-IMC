import cv2
import numpy as np
from sklearn.cluster import DBSCAN


def select_pairs(descriptors, names, min_k=10, max_k=40, sim_thr=0.5):
    sim = descriptors @ descriptors.T
    np.fill_diagonal(sim, -1.0)
    n = len(names)
    chosen = set()
    for i in range(n):
        order = np.argsort(-sim[i])[: max(0, min(max_k, n - 1))]
        keep = [j for rank, j in enumerate(order) if rank < min_k or sim[i, j] >= sim_thr]
        for j in keep:
            chosen.add((min(i, j), max(i, j)))
    return [(names[i], names[j]) for i, j in sorted(chosen)]


def dbscan_filter(k0, k1, size0, size1, eps_frac=0.04, min_samples=5):
    if len(k0) < min_samples:
        return np.zeros(len(k0), dtype=bool)
    eps0 = eps_frac * max(size0)
    eps1 = eps_frac * max(size1)
    l0 = DBSCAN(eps=eps0, min_samples=min_samples).fit_predict(k0)
    l1 = DBSCAN(eps=eps1, min_samples=min_samples).fit_predict(k1)
    return (l0 >= 0) & (l1 >= 0)


def ransac_filter(k0, k1, threshold_px=1.5, confidence=0.9999, max_iters=10000):
    if len(k0) < 8:
        return np.zeros(len(k0), dtype=bool)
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
        return mask.ravel().astype(bool)
    return np.zeros(len(k0), dtype=bool)


class KeypointStore:
    def __init__(self):
        self.index = {}
        self.coords = {}

    def add(self, name, kpts):
        table = self.index.setdefault(name, {})
        store = self.coords.setdefault(name, [])
        q = np.round(kpts).astype(np.int64)
        out = np.empty(len(q), dtype=np.int64)
        for n in range(len(q)):
            key = (int(q[n, 0]), int(q[n, 1]))
            idx = table.get(key)
            if idx is None:
                idx = len(store)
                table[key] = idx
                store.append(kpts[n])
            out[n] = idx
        return out

    def arrays(self):
        return {k: np.asarray(v, dtype=np.float32).reshape(-1, 2) for k, v in self.coords.items()}


def add_pair_matches(store, matches, a, b, k0, k1):
    i0 = store.add(a, k0)
    i1 = store.add(b, k1)
    pairs = np.unique(np.stack([i0, i1], axis=1), axis=0)
    matches[(a, b)] = pairs.astype(np.uint32)


def dedupe_with_scores(k0, k1, scores):
    key = np.round(np.hstack([k0, k1])).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx = np.sort(idx)
    return k0[idx], k1[idx], scores[idx]
