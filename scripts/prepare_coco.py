"""Prepare a reproducible subset of COCO 2017 validation images and captions."""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="Official annotations ZIP or validation captions JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--seed", type=int, default=532)
    parser.add_argument("--local-images", type=Path, help="Existing directory of COCO val2017 JPEGs")
    args = parser.parse_args()

    if args.annotations.suffix == ".zip":
        with ZipFile(args.annotations) as archive:
            source = json.loads(archive.read("annotations/captions_val2017.json"))
    else:
        source = json.loads(args.annotations.read_text(encoding="utf-8"))

    captions = defaultdict(list)
    for caption in source["annotations"]:
        captions[caption["image_id"]].append(caption)
    image_ids = {image["id"] for image in source["images"]}
    eligible = sorted(image_ids & captions.keys())
    if not 0 < args.images <= len(eligible):
        parser.error(f"--images must be between 1 and {len(eligible)}")
    selected = random.Random(args.seed).sample(eligible, args.images)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    def fetch(image_id: int) -> dict:
        filename = f"{image_id:012d}.jpg"
        destination = image_dir / filename
        if args.local_images:
            payload = (args.local_images / filename).read_bytes()
        elif destination.exists():
            payload = destination.read_bytes()
        else:
            url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{filename}"
            with urlopen(url, timeout=30) as response:
                payload = response.read()
        if not payload.startswith(b"\xff\xd8"):
            raise ValueError(f"{filename} is missing its JPEG header")
        if not destination.exists() or args.local_images:
            destination.write_bytes(payload)
        caption = min(captions[image_id], key=lambda item: item["id"])
        return {"image_id": image_id, "filename": filename, "caption_id": caption["id"],
                "caption": caption["caption"]}

    with ThreadPoolExecutor(max_workers=6) as executor:
        records = list(executor.map(fetch, selected))
    manifest = {"dataset": "COCO 2017 validation", "seed": args.seed, "images": records}
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(records)} COCO validation image/caption pairs")


if __name__ == "__main__":
    main()
