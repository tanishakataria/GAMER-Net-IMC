"""Prepare a CampusVision public-photo dataset from its source URLs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
from urllib.request import urlopen

from PIL import Image, ImageOps

SCEAUX = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"
OPENMVG = "https://raw.githubusercontent.com/openMVG/Image_datasets/main/"
OUTLIERS = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/"
OUTLIER_FILES = "astronaut.png brick.png camera.png chelsea.png clock_motion.png coins.png grass.png gravel.png horse.png moon.png rocket.jpg".split()


def write_example(source, output):
    with Image.open(source) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
        photo.thumbnail((900, 900), Image.Resampling.LANCZOS)
        photo.save(output, "JPEG", quality=94, exif=photo.getexif())


def select_sources(root, pilot):
    sceaux_files = [f"100_{i}.JPG" for i in range(7100, 7111)]
    selected = [(root / "sceaux" / name, "Sceaux Castle", SCEAUX + name) for name in sceaux_files]
    selected.extend((root / "outliers" / name, "OUTLIER", OUTLIERS + name) for name in OUTLIER_FILES)
    if not pilot:
        for scene, directory, filenames in (
            ("Palm Desert", "Drone/Palm_Desert_Micro", [f"DJI_{i:04}.JPG" for i in range(42, 57) if i not in (48, 52)]),
            ("OpenMVG Flat", "360_dataset/360_Flat/images", [f"R001{i:04}.JPG" for i in range(210, 221)]),
        ):
            selected.extend((root / "openmvg" / name, scene, f"{OPENMVG}{directory}/{name}")
                            for name in filenames)
    random.Random(14).shuffle(selected)
    return selected


def download(example):
    path, _, url = example
    if path.is_file():
        try:
            with Image.open(path) as image:
                image.load()
            return
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    with urlopen(url, timeout=120) as response:
        temporary.write_bytes(response.read())
    with Image.open(temporary) as image:
        image.load()
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path, help="New directory for prepared data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Use only Sceaux Castle and outliers")
    args = parser.parse_args()
    selected = select_sources(args.downloads, args.pilot)
    if args.download:
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(download, selected))
    for source, _, _ in selected:
        with Image.open(source) as image:
            image.load()
    images = args.output / "images"
    images.mkdir(parents=True)
    with (args.output / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "scene", "is_outlier", "capture_notes",
                         "transformation", "source_member", "source_url"))
        for i, (source, scene, url) in enumerate(selected, 1):
            filename = f"img_{i:04d}.jpg"
            write_example(source, images / filename)
            writer.writerow((filename, scene, str(scene == "OUTLIER").lower(),
                             "Public sample image", "Long edge at most 900px, JPEG", source.name, url))
    print(f"Wrote {len(selected)} images to {args.output}")


if __name__ == "__main__":
    main()

