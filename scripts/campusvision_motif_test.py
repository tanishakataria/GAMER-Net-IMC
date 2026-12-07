"""Measure false geometric links between unrelated images with a repeated motif."""
import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np

from imc.campusvision import extract, get_matches, mutual_matches, read_images, verify_pair, write_csv

NAMES = ("astronaut.png", "camera.png", "chelsea.png", "gravel.png", "coins.png", "rocket.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outliers", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cv2.setNumThreads(3)
    originals = {name: cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
                 for name, image in read_images(args.outliers, NAMES).items()}
    rng = np.random.default_rng(2026)
    tile = np.full((56, 56), 225, dtype=np.uint8)
    for _ in range(18):
        x, y = rng.integers(5, 51, size=2).tolist()
        cv2.circle(tile, (x, y), int(rng.integers(2, 6)), int(rng.integers(10, 135)), -1)
    rows = []
    positions = [(50 + x * 130, 40 + y * 95) for y in range(4) for x in range(4)]
    for copies in (0, 4, 16):
        images = {}
        for i, (name, original) in enumerate(originals.items()):
            image = original.copy()
            for x, y in positions[:copies]:
                image[y + 2*i:y + 2*i + 56, x + 3*i:x + 3*i + 56] = tile
            images[name] = image
        montage = np.hstack([images[name] for name in NAMES[:2]])
        cv2.imwrite(str(args.output / f"motif_{copies:02}.jpg"), montage)
        features = extract(images, "SIFT")
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for a, b in itertools.combinations(NAMES, 2):
            raw, filtered = get_matches(matcher, features[a][1], features[b][1], .75)
            fundamental, homography = verify_pair(features[a][0], features[b][0], filtered, 2.)
            count = int(fundamental.sum())
            mutual = mutual_matches(matcher, features[a][1], features[b][1], .75, filtered)
            mutual_fundamental, _ = verify_pair(features[a][0], features[b][0], mutual, 2.)
            mutual_count = int(mutual_fundamental.sum())
            rows.append(dict(copies=copies, image_a=a, image_b=b, raw=len(raw),
                             filtered=len(filtered), fundamental=count, homography=int(homography.sum()),
                             false_edge=count >= 15 and count >= .2 * len(filtered),
                             mutual_filtered=len(mutual), mutual_fundamental=mutual_count,
                             mutual_false_edge=mutual_count >= 15 and mutual_count >= .2 * len(mutual)))
    write_csv(args.output / "motif_pairs.csv", tuple(rows[0]), rows)


if __name__ == "__main__":
    main()

