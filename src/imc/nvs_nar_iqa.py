"""
NVS-NAR-IQA: Non-Aligned Reference Image Quality Assessment for Novel View Synthesis.
Evaluates the geometric fidelity of NeRF and 3D Gaussian Splatting synthesized views
against non-aligned reference views using GAMER-Net feature matching and epipolar geometry.
Reference: https://live.ece.utexas.edu/research/NVS_NAR_IQA/NVS-NAR-IQA.html
"""

import math
import numpy as np
from scipy.stats import rankdata


def compute_symmetric_epipolar_distance(k0: np.ndarray, k1: np.ndarray, F: np.ndarray) -> np.ndarray:
    """
    Computes symmetric epipolar distance (SED) in pixels for correspondences under fundamental matrix F.
    Each point-to-line distance is squared before taking their root mean square.
    """
    if len(k0) == 0 or F is None:
        return np.array([])
    n = len(k0)
    p0 = np.hstack([k0, np.ones((n, 1))])
    p1 = np.hstack([k1, np.ones((n, 1))])
    
    # Epipolar lines
    lines1 = (F @ p0.T).T       # lines in image 1 corresponding to points in image 0
    lines0 = (F.T @ p1.T).T     # lines in image 0 corresponding to points in image 1
    
    # Algebraic error x'^T F x
    alg_error = np.sum(p1 * (F @ p0.T).T, axis=1)
    
    denom1 = lines1[:, 0]**2 + lines1[:, 1]**2 + 1e-12
    denom0 = lines0[:, 0]**2 + lines0[:, 1]**2 + 1e-12
    
    dist1 = (alg_error**2) / denom1
    dist0 = (alg_error**2) / denom0
    return np.sqrt((dist1 + dist0) / 2.0)


def compute_geometric_nvs_quality(
    k0: np.ndarray,
    k1: np.ndarray,
    mask_inliers: np.ndarray,
    F: np.ndarray,
    alpha: float = 0.6,
    sigma_d: float = 2.5
) -> dict:
    """
    Computes the geometric quality score of a synthesized novel view against a non-aligned reference.
    Returns:
        dict with inlier_ratio, mean_epipolar_error, and overall geometric_quality_score [0, 100].
    """
    total = len(k0)
    if total == 0:
        return {"inlier_ratio": 0.0, "mean_epipolar_error": 999.0, "geometric_quality_score": 0.0}
    
    inliers = int(mask_inliers.sum())
    inlier_ratio = inliers / total
    
    if inliers > 0 and F is not None:
        sed = compute_symmetric_epipolar_distance(k0[mask_inliers], k1[mask_inliers], F)
        mean_epi = float(np.mean(sed)) if len(sed) > 0 else 999.0
    else:
        mean_epi = 999.0
        
    # Geometric quality formula: weighted combination of inlier density and epipolar precision
    epi_factor = math.exp(-mean_epi / sigma_d) if mean_epi < 900.0 else 0.0
    quality_score = 100.0 * (alpha * inlier_ratio + (1.0 - alpha) * epi_factor)
    
    return {
        "inliers": inliers,
        "total_matches": total,
        "inlier_ratio": round(inlier_ratio * 100.0, 2),
        "mean_epipolar_error_px": round(mean_epi, 3),
        "geometric_quality_score": round(quality_score, 2)
    }


def compute_correlations(predicted_scores: list, ground_truth_mos: list) -> dict:
    """
    Computes Spearman Rank Order Correlation (SRCC) and Pearson Linear Correlation (PLCC).
    """
    x = np.asarray(predicted_scores, dtype=float)
    y = np.asarray(ground_truth_mos, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Predictions and MOS must be equal-length finite vectors.")
    n = len(x)
    if n < 3:
        return {"srcc": 0.0, "plcc": 0.0}
    
    # Pearson
    x_diff = x - np.mean(x)
    y_diff = y - np.mean(y)
    denom = np.sqrt(np.sum(x_diff**2) * np.sum(y_diff**2))
    plcc = float(np.sum(x_diff * y_diff) / denom) if denom > 1e-12 else 0.0
    
    # Spearman
    rx = rankdata(x)
    ry = rankdata(y)
    rx_diff = rx - np.mean(rx)
    ry_diff = ry - np.mean(ry)
    denom_r = np.sqrt(np.sum(rx_diff**2) * np.sum(ry_diff**2))
    srcc = float(np.sum(rx_diff * ry_diff) / denom_r) if denom_r > 1e-12 else 0.0
    
    return {"srcc": round(srcc, 4), "plcc": round(plcc, 4)}
