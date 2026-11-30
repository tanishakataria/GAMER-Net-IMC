import contextlib
import gc
import io
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
MIN_MODEL_IMAGES = 3


def vec_to_str(values):
    return ";".join(f"{float(x):.9f}" for x in np.asarray(values, dtype=float).reshape(-1))


def nan_str(n):
    return ";".join(["nan"] * n)


def list_images(folder):
    return sorted(p.name for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def exhaustive_pairs(names):
    names = list(names)
    return [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]


def write_pairs_file(pairs, path):
    with open(path, "w") as f:
        for a, b in pairs:
            f.write(f"{a} {b}\n")


def load_hloc_arrays(feature_path, match_path, pairs, min_matches=1):
    import h5py

    keypoints, matches = {}, {}
    with h5py.File(str(feature_path), "r") as ff:
        for name in ff.keys():
            keypoints[name] = ff[name]["keypoints"][:].astype(np.float32)
    with h5py.File(str(match_path), "r") as mf:
        for a, b in pairs:
            m0 = None
            if a in mf and b in mf[a]:
                m0 = mf[a][b]["matches0"][:]
                idx = np.where(m0 > -1)[0]
                arr = np.stack([idx, m0[idx]], axis=-1)
            elif b in mf and a in mf[b]:
                m0 = mf[b][a]["matches0"][:]
                idx = np.where(m0 > -1)[0]
                arr = np.stack([m0[idx], idx], axis=-1)
            if m0 is not None and len(arr) >= min_matches:
                matches[(a, b)] = arr.astype(np.uint32)
    return keypoints, matches


def sfm_from_arrays(
    image_dir,
    image_names,
    keypoints,
    matches,
    work_dir,
    mapper_options=None,
    min_pair_matches=15,
    ransac_trials=20000,
    min_inlier_ratio=0.1,
    num_threads=8,
    min_model_size=MIN_MODEL_IMAGES,
):
    import pycolmap

    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True)
    db_path = work_dir / "database.db"

    pairs = [(a, b) for (a, b), m in matches.items() if len(m) >= min_pair_matches]
    if not pairs:
        return {}

    with pycolmap.Database.open(str(db_path)) as _:
        pass
    pycolmap.import_images(
        str(db_path), str(image_dir), pycolmap.CameraMode.AUTO, image_names=list(image_names)
    )
    with pycolmap.Database.open(str(db_path)) as db:
        ids = {img.name: img.image_id for img in db.read_all_images()}
        for name, image_id in ids.items():
            kp = keypoints.get(name)
            if kp is not None and len(kp) > 0:
                db.write_keypoints(image_id, np.ascontiguousarray(kp, dtype=np.float32) + 0.5)
        for a, b in pairs:
            db.write_matches(ids[a], ids[b], np.ascontiguousarray(matches[(a, b)], dtype=np.uint32))

    pairs_path = work_dir / "pairs.txt"
    write_pairs_file(pairs, pairs_path)
    pycolmap.verify_matches(
        str(db_path),
        str(pairs_path),
        options=dict(ransac=dict(max_num_trials=ransac_trials, min_inlier_ratio=min_inlier_ratio)),
    )
    options = {"num_threads": num_threads, "min_model_size": min_model_size}
    if mapper_options:
        options.update(mapper_options)
    models = pycolmap.incremental_mapping(
        str(db_path), str(image_dir), str(models_dir), options=options
    )
    return dict(models)


def models_to_predictions(models, image_names, min_images=MIN_MODEL_IMAGES):
    predictions = {name: None for name in image_names}
    ranked = sorted(models.items(), key=lambda kv: kv[1].num_reg_images(), reverse=True)
    cluster_id = 0
    for _, rec in ranked:
        if rec.num_reg_images() < min_images:
            continue
        for image in rec.images.values():
            if image.name not in predictions or predictions[image.name] is not None:
                continue
            pose = image.cam_from_world()
            predictions[image.name] = {
                "cluster": cluster_id,
                "R": np.asarray(pose.rotation.matrix(), dtype=float),
                "t": np.asarray(pose.translation, dtype=float),
            }
        cluster_id += 1
    return predictions


def predictions_to_dataframe(dataset, image_names, predictions):
    rows = []
    for name in image_names:
        pred = predictions.get(name)
        if pred is None:
            rows.append(
                {
                    "dataset": dataset,
                    "scene": "outliers",
                    "image": name,
                    "rotation_matrix": nan_str(9),
                    "translation_vector": nan_str(3),
                }
            )
        else:
            rows.append(
                {
                    "dataset": dataset,
                    "scene": f"cluster{pred['cluster']}",
                    "image": name,
                    "rotation_matrix": vec_to_str(pred["R"]),
                    "translation_vector": vec_to_str(pred["t"]),
                }
            )
    return pd.DataFrame(rows)


_SCORE_LINE = re.compile(
    r"^(?P<name>.+?):\s*score=(?P<score>[\d.]+)%\s*\(mAA=(?P<maa>[\d.]+)%,\s*clusterness=(?P<clu>[\d.]+)%\)"
)


def parse_metric_output(text):
    rows = []
    for line in text.splitlines():
        m = _SCORE_LINE.match(line.strip())
        if m:
            rows.append(
                {
                    "dataset": m.group("name"),
                    "score": float(m.group("score")),
                    "mAA": float(m.group("maa")),
                    "clusterness": float(m.group("clu")),
                }
            )
    return rows


def score_submission(metric_module, user_df, labels, thresholds, tmp_dir=None):
    datasets = sorted(user_df["dataset"].unique())
    tmp = Path(tmp_dir) if tmp_dir else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    gt_csv, th_csv, user_csv = tmp / "gt.csv", tmp / "thr.csv", tmp / "user.csv"
    labels[labels["dataset"].isin(datasets)].to_csv(gt_csv, index=False)
    thresholds[thresholds["dataset"].isin(datasets)].to_csv(th_csv, index=False)
    user_df[["dataset", "scene", "image", "rotation_matrix", "translation_vector"]].to_csv(
        user_csv, index=False
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        raw = metric_module.score(
            gt_csv=str(gt_csv),
            user_csv=str(user_csv),
            thresholds_csv=str(th_csv),
            mask_csv=None,
            inl_cf=0,
            strict_cf=-1,
            verbose=True,
        )
    rows = parse_metric_output(buffer.getvalue())
    per_dataset = {r["dataset"]: r for r in rows if not r["dataset"].lower().startswith("average")}
    overall = next((r for r in rows if r["dataset"].lower().startswith("average")), None)
    return per_dataset, overall, raw, buffer.getvalue()


def gpu_reset():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    gc.collect()


def gpu_peak_mb():
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    except Exception:
        pass
    return float("nan")


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.time() - self.start, 2)
