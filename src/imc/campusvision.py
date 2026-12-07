"""CampusVision inference, labeled experiments and COLMAP export."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score, precision_recall_fscore_support

from .gamer import cluster_scenes, ransac_with_model
from .imc_common import list_images, sfm_from_arrays

OUTLIER = "OUTLIER"
MANIFEST_FIELDS = ("image_id", "scene", "is_outlier", "capture_notes", "transformation")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_labels(path, names):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(MANIFEST_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {', '.join(MANIFEST_FIELDS)}")
        for row in reader:
            name = row["image_id"]
            outlier = row["is_outlier"].strip().lower()
            scene = row["scene"].strip()
            if name in labels or outlier not in {"true", "false", "1", "0"}:
                raise ValueError(f"Duplicate image ID or invalid is_outlier for {name}")
            if outlier in {"true", "1"}:
                labels[name] = OUTLIER
            elif scene and scene.upper() != OUTLIER and scene != "-1":
                labels[name] = scene
            else:
                raise ValueError(f"Missing scene label for {name}")
    if set(labels) != set(names):
        raise ValueError("Manifest IDs must match the image filenames exactly")
    if sum(label != OUTLIER for label in labels.values()) < 2:
        raise ValueError("Labeled evaluation requires at least two genuine images")
    return labels


def read_images(folder, names):
    images = {}
    for name in names:
        pixels = cv2.imdecode(np.fromfile(folder / name, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if pixels is None:
            raise ValueError(f"Could not read image {name}")
        images[name] = pixels
    return images


def save_image(path, pixels):
    ok, encoded = cv2.imencode(".jpg", pixels)
    if not ok:
        raise OSError(f"Could not encode {path}")
    encoded.tofile(path)


def extract(images, method):
    detector = cv2.SIFT_create(nfeatures=2200) if method == "SIFT" else cv2.ORB_create(nfeatures=2200)
    return {name: detector.detectAndCompute(pixels, None) for name, pixels in images.items()}


def get_matches(matcher, descriptors_a, descriptors_b, ratio):
    if descriptors_a is None or descriptors_b is None or len(descriptors_b) < 2:
        return [], []
    neighbors = [m for m in matcher.knnMatch(descriptors_a, descriptors_b, k=2) if len(m) == 2]
    return [a for a, _ in neighbors], [a for a, b in neighbors if a.distance < ratio * b.distance]


def mutual_matches(matcher, descriptors_a, descriptors_b, ratio, forward):
    _, reverse = get_matches(matcher, descriptors_b, descriptors_a, ratio)
    reverse_indices = {(match.trainIdx, match.queryIdx) for match in reverse}
    return [match for match in forward if (match.queryIdx, match.trainIdx) in reverse_indices]


def verify_pair(key_a, key_b, matches, threshold):
    if len(matches) < 4:
        empty = np.zeros(len(matches), dtype=bool)
        return empty, empty
    first = np.float32([key_a[m.queryIdx].pt for m in matches])
    second = np.float32([key_b[m.trainIdx].pt for m in matches])
    fundamental, _ = ransac_with_model(first, second, threshold, max_iters=3500)
    _, homography = cv2.findHomography(first, second, cv2.RANSAC, threshold, maxIters=3500)
    if homography is None:
        homography = np.zeros(len(matches), dtype=bool)
    return fundamental, homography.ravel().astype(bool)


def metrics_for(labels, predictions):
    genuine = [n for n, label in labels.items() if label != OUTLIER]
    ari = adjusted_rand_score(
        [labels[n] for n in genuine],
        [f"rejected:{n}" if predictions[n] == OUTLIER else predictions[n] for n in genuine],
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        [labels[n] == OUTLIER for n in labels],
        [predictions[n] == OUTLIER for n in labels],
        average="binary", zero_division=0,
    )
    return {"ari": ari, "outlier_precision": precision, "outlier_recall": recall, "outlier_f1": f1}


def plot_graph(graph, predictions, path):
    groups = sorted(set(predictions.values()) - {OUTLIER})
    color = {g: i for i, g in enumerate(groups)}
    positions = nx.spring_layout(graph, seed=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    nx.draw_networkx_edges(graph, positions, alpha=0.25, ax=ax)
    for name in graph:
        value = predictions[name]
        nx.draw_networkx_nodes(graph, positions, nodelist=[name], node_size=90,
                               node_color="#777777" if value == OUTLIER else f"C{color[value] % 10}", ax=ax)
    ax.set_title("Verified image links and predicted scenes (grey = outlier)")
    ax.set_axis_off()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_pair(folder, images, features, pair, matches, label):
    a, b = pair
    graphic = cv2.drawMatches(
        images[a], features[a][0], images[b], features[b][0], matches[:50], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(folder / f"{label}.jpg", graphic)


def run(images, method, ratio, threshold, min_inliers, output, labels=None, evidence=False,
        mutual=False):
    output.mkdir()
    features = extract(images, method)
    matcher = cv2.BFMatcher(cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING)
    graph = nx.Graph()
    graph.add_nodes_from(images)
    matched_indices, pair_rows, examples = {}, [], {}
    for a, b in itertools.combinations(images, 2):
        raw, filtered = get_matches(matcher, features[a][1], features[b][1], ratio)
        if mutual:
            filtered = mutual_matches(matcher, features[a][1], features[b][1], ratio, filtered)
        fundamental, homography = verify_pair(features[a][0], features[b][0], filtered, threshold)
        verified = [m for m, valid in zip(filtered, fundamental) if valid]
        weight = len(verified)
        accepted = weight >= min_inliers and weight / max(1, len(filtered)) >= 0.2
        if accepted:
            graph.add_edge(a, b, weight=float(np.log1p(weight)), inliers=weight)
            matched_indices[a, b] = np.asarray([(m.queryIdx, m.trainIdx) for m in verified], dtype=np.uint32)
        pair_rows.append(dict(image_a=a, image_b=b, raw=len(raw), filtered=len(filtered),
                              fundamental=weight, homography=int(homography.sum()), accepted=accepted))
        if evidence:
            if labels:
                kind = "same_scene" if labels[a] == labels[b] != OUTLIER else "different_scene"
            else:
                kind = "accepted_pair" if accepted else "rejected_pair"
            rank = (weight, len(filtered), len(raw)) if kind in {"same_scene", "accepted_pair"} else (
                len(filtered) - weight, len(filtered), len(raw))
            if kind not in examples or rank > examples[kind][0]:
                examples[kind] = (rank, (a, b), raw, filtered, verified,
                                  [m for m, valid in zip(filtered, homography) if valid])
    weights = {(a, b): d["weight"] for a, b, d in graph.edges(data=True)}
    groups, outliers = cluster_scenes(list(images), weights, min_cluster=3, min_strength=0.01)
    predictions = {n: f"scene_{i}" for i, group in enumerate(groups, 1) for n in group}
    predictions.update(dict.fromkeys(outliers, OUTLIER))
    write_csv(output / "predictions.csv", ("image_id", "predicted_scene"),
              ({"image_id": n, "predicted_scene": predictions[n]} for n in images))
    write_csv(output / "pair_metrics.csv", ("image_a", "image_b", "raw", "filtered", "fundamental",
                                            "homography", "accepted"), pair_rows)
    nx.write_graphml(graph, output / "similarity_graph.graphml")
    if evidence:
        plot_graph(graph, predictions, output / "similarity_graph.png")
        sample_names = set()
        for kind, (_, pair, raw, filtered, verified, homography) in examples.items():
            sample_names.update(pair)
            for stage, matches in (("raw", raw), ("ratio_test", filtered), ("fundamental", verified),
                                   ("homography", homography)):
                draw_pair(output, images, features, pair, matches, f"{kind}_{stage}")
        write_csv(output / "keypoints.csv", ("image_id", "count"),
                  ({"image_id": n, "count": len(features[n][0])} for n in images))
        for n in sorted(sample_names):
            graphic = cv2.drawKeypoints(images[n], features[n][0], None,
                                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            save_image(output / f"keypoints_{n}.jpg", graphic)
    if labels:
        write_csv(output / "label_comparison.csv", ("image_id", "true_scene", "predicted_scene"),
                  ({"image_id": n, "true_scene": labels[n], "predicted_scene": predictions[n]} for n in images))
    return features, matched_indices, predictions


def plot_reconstruction(points, centers, path):
    low, high = np.percentile(points, (1, 99), axis=0)
    inside = np.all((points >= low) & (points <= high), axis=1)
    visible = points[inside] if np.any(inside) else points
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*visible[::max(1, len(visible) // 10000)].T, s=4, alpha=0.32, label="Sparse points")
    ax.scatter(*centers.T, s=38, color="#E66C17", label="Registered camera centers")
    ranges = np.ptp(np.concatenate((visible, centers)), axis=0)
    ax.set_box_aspect(np.maximum(ranges, ranges.max() * .15))
    ax.set(xlabel="X", ylabel="Y", zlabel="Z")
    ax.legend()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def reconstruct(folder, features, matches, names, output, min_inliers):
    if len(names) < 10:
        raise ValueError("Select at least 10 overlapping inputs for reconstruction")
    output.mkdir()
    selected = set(names)
    keypoints = {n: np.asarray([k.pt for k in features[n][0]], dtype=np.float32).reshape(-1, 2) for n in names}
    pairs = {pair: m for pair, m in matches.items() if set(pair).issubset(selected)}
    models = sfm_from_arrays(folder, names, keypoints, pairs, output / "colmap",
                             min_pair_matches=min_inliers, num_threads=4)
    if not models:
        raise RuntimeError("COLMAP found no sparse reconstruction for the selected scene")
    model = max(models.values(), key=lambda m: m.num_reg_images())
    model.export_PLY(str(output / "sparse_points.ply"))
    registered = [model.image(i) for i in model.reg_image_ids()]
    centers = np.asarray([image.cam_from_world().inverse().translation for image in registered])
    points = np.asarray([point.xyz for point in model.points3D.values()])
    errors = np.asarray([point.error for point in model.points3D.values()])
    plot_reconstruction(points, centers, output / "cameras_and_points.png")
    summary = {"input_images": len(names), "registered_images": len(registered),
               "points_3d": len(points), "point_error_mean_px": float(errors.mean()),
               "point_error_median_px": float(np.median(errors)),
               "point_error_p90_px": float(np.percentile(errors, 90))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "camera_centers.csv", ("image_id", "x", "y", "z"),
              (dict(image_id=image.name, x=xyz[0], y=xyz[1], z=xyz[2])
               for image, xyz in zip(registered, centers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path, help="New directory for run outputs")
    parser.add_argument("--manifest", type=Path, help="Development labels only")
    parser.add_argument("--method", choices=("SIFT", "ORB"), default="SIFT")
    parser.add_argument("--ratio", type=float, default=.75, help="Lowe ratio for a single run")
    parser.add_argument("--ransac-px", type=float, default=2., help="Geometry tolerance for a single run")
    parser.add_argument("--min-inliers", type=int, default=15, help="Minimum graph-edge inliers for a single run")
    parser.add_argument("--mutual", action="store_true", help="Require the ratio test in both directions")
    parser.add_argument("--experiments", action="store_true")
    parser.add_argument("--reconstruct-scene", help="Scene label from the approved development manifest")
    args = parser.parse_args()
    if not (0 < args.ratio < 1 and 0 < args.ransac_px < float("inf") and args.min_inliers >= 8):
        parser.error("Use a ratio between 0 and 1, a finite positive RANSAC tolerance, and at least 8 inliers")
    cv2.setNumThreads(4)
    if (args.experiments or args.reconstruct_scene) and not args.manifest:
        parser.error("Experiments and reconstruction scene selection require development labels")
    names = list_images(args.images)
    if len(names) < 2:
        parser.error("Provide a folder containing at least two PNG or JPEG images")
    labels = read_labels(args.manifest, names) if args.manifest else None
    images = read_images(args.images, names)
    if args.reconstruct_scene and sum(v == args.reconstruct_scene for v in labels.values()) < 10:
        parser.error("The selected scene must contain at least 10 labeled images")
    args.output.mkdir(parents=True)
    controls = [
        ("sift_baseline", "SIFT", .75, 2., 15),
        ("orb_baseline", "ORB", .75, 2., 15),
        ("ratio_080", "SIFT", .80, 2., 15),
        ("ransac_3px", "SIFT", .75, 3., 15),
        ("min_inliers_25", "SIFT", .75, 2., 25),
    ]
    configs = controls if args.experiments else [
        ("inference", args.method, args.ratio, args.ransac_px, args.min_inliers)
    ]
    result_rows = []
    reconstruction_inputs = None
    for name, method, ratio, threshold, minimum in configs:
        print(f"Running {name} on {len(names)} images", flush=True)
        features, matches, predictions = run(images, method, ratio, threshold, minimum, args.output / name,
                                             labels, evidence=name in {"sift_baseline", "orb_baseline", "inference"},
                                             mutual=args.mutual)
        if labels:
            result_rows.append(dict(run=name, method=method, ratio=ratio, ransac_px=threshold,
                                    min_inliers=minimum, **metrics_for(labels, predictions)))
        if args.reconstruct_scene and name in {"inference", "sift_baseline"}:
            scene_names = [n for n in names if labels[n] == args.reconstruct_scene]
            reconstruction_inputs = (features, matches, scene_names, minimum)
    if result_rows:
        write_csv(args.output / "experiment_metrics.csv", tuple(result_rows[0]), result_rows)
    if reconstruction_inputs is not None:
        features, matches, scene_names, minimum = reconstruction_inputs
        reconstruct(args.images, features, matches, scene_names, args.output / "reconstruction", minimum)


if __name__ == "__main__":
    main()
