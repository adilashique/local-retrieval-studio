"""Render report charts from the measured JSON results."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def chart(filename, title, panels):
    image = Image.new("RGB", (1450, 620), "#f6faf8")
    draw = ImageDraw.Draw(image)
    bold = ImageFont.load_default(38)
    medium = ImageFont.load_default(28)
    small = ImageFont.load_default(23)
    draw.text((52, 36), title, font=bold, fill="#163729")
    for panel_index, (heading, labels, values, precision, ranges) in enumerate(panels):
        left = 52 + panel_index * 700
        draw.text((left, 127), heading, font=medium, fill="#163729")
        upper = max(high for _, high in ranges) if ranges else max(values)
        for index, (label, value) in enumerate(zip(labels, values, strict=True)):
            y = 195 + index * 105
            origin = left + 135
            length = 350 * value / upper
            draw.text((left, y + 9), label, font=small, fill="#213e35")
            draw.rounded_rectangle((origin, y, origin + length, y + 42), radius=8, fill="#21855d")
            if ranges:
                low, high = ranges[index]
                x1, x2 = (origin + 350 * edge / upper for edge in (low, high))
                draw.line((x1, y + 21, x2, y + 21), fill="#132d44", width=4)
                for x in (x1, x2):
                    draw.line((x, y + 14, x, y + 28), fill="#132d44", width=4)
            draw.text((left + 504, y + 8), f"{value:.{precision}f}", font=small, fill="#213e35")
    draw.text((52, 548), "Local Retrieval Studio  •  CPU runs, AMD Ryzen 7 7730U", font=small, fill="#426052")
    destination = ROOT / "charts" / filename
    destination.parent.mkdir(exist_ok=True)
    image.save(destination)


def main():
    workers = load("squad-workers-summary")["summary"]
    labels = [f"{count} workers" for count in workers]
    panels = []
    for heading, key, precision in (
        ("Throughput (documents/sec)", "documents_per_second", 3),
        ("Search p95 under load (ms)", "loaded_p95_ms", 1),
    ):
        stats = [group[key] for group in workers.values()]
        panels.append((heading, labels, [m["median"] for m in stats], precision,
                       [(m["min"], m["max"]) for m in stats]))
    chart("worker-scaling.png", "Worker scaling  |  Median and min–max of three trials", panels)

    sweep = load("squad-batch-sizes")["trials"]
    labels = [f'Batch {row["embedding_batch_size"]}' for row in sweep]
    chart("batch-size.png", "Embedding batch size  |  Two workers, one trial per setting", [
        ("Throughput (documents/sec)", labels, [t["documents_per_second"] for t in sweep], 3, None),
        ("Peak memory (MiB)", labels, [t["peak_rss_through_ingestion_mib"] for t in sweep], 0, None),
    ])

    corpus = load("library-scale")["trials"]
    labels = [f'{t["files"]:,} files' for t in corpus]
    chart("library-scale.png", "Library size  |  40% SQuAD documents, 60% COCO images", [
        ("Throughput (files/sec)", labels, [t["files_per_second"] for t in corpus], 2, None),
        ("First image search (ms)", labels,
         [t["image_search"]["first_query_with_index_build_ms"] for t in corpus], 1, None),
    ])
    largest = corpus[-1]
    chart("query-cache.png", "Query cache  |  Median latency with 1,000 files", [
        (f"{label} search (ms)", ["Cache miss", "Cache hit"],
         [largest[key][state]["median_ms"] for state in ("cache_cold", "cache_warm")], 1, None)
        for label, key in (("Document", "document_search"), ("Image", "image_search"))
    ])


if __name__ == "__main__":
    main()
