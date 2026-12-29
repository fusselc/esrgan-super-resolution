"""Generate project-authored synthetic HR fixtures (no network required)."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw


def prepare(root: Path) -> dict:
    """Generate deterministic, disjoint train/validation images and a manifest."""
    manifest = {"source": "Original procedural geometry; repository MIT license",
                "generator": "prepare_demo_data.py v1", "images": []}
    for split, seeds in (("train", range(10, 16)), ("validation", range(100, 104))):
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            rng = Random(seed)
            image = Image.new("RGB", (128, 128), (18, 25, 39))
            draw = ImageDraw.Draw(image)
            for _ in range(24):
                x, y = rng.randrange(90), rng.randrange(90)
                w, h = rng.randrange(4, 39), rng.randrange(4, 39)
                color = tuple(rng.randrange(30, 256) for _ in range(3))
                if rng.randrange(2):
                    draw.ellipse((x, y, x+w, y+h), fill=color)
                else:
                    draw.rectangle((x, y, x+w, y+h), fill=color)
            path = directory / f"fixture_{seed}.png"
            if path.exists():
                # Never silently replace an existing user's source image.
                with Image.open(path) as existing:
                    if existing.convert("RGB").tobytes() != image.tobytes():
                        raise ValueError(f"Existing fixture differs: {path}")
            else:
                image.save(path)
            manifest["images"].append({"split": split, "seed": seed,
                                       "path": path.relative_to(root).as_posix(),
                                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for split in ("train", "validation"):
        expected = {root / row["path"] for row in manifest["images"] if row["split"] == split}
        if set((root / split).iterdir()) != expected:
            raise ValueError(f"Unexpected files in {root / split}; use a new demo directory.")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    result = prepare(args.output)
    print(f"Prepared {len(result['images'])} images in {args.output}; see manifest.json")
