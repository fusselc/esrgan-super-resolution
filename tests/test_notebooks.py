"""Sanity checks for notebook labels and path setup."""

import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def _notebook_source(name: str) -> str:
    payload = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    chunks = []
    for cell in payload["cells"]:
        source = cell.get("source", [])
        if isinstance(source, list):
            chunks.append("".join(source))
        else:
            chunks.append(source)
    return "\n".join(chunks)


def test_astronomy_crop_is_labeled_top_left():
    source = _notebook_source("astronomy_pipeline.ipynb")
    assert "top-left quadrant" in source
    assert "top-right quadrant" not in source
    assert "crop = (0, 0, H//2, W//2)" in source


def test_notebooks_resolve_paths_from_repo_root():
    for name in ("astronomy_pipeline.ipynb", "demo_upscale.ipynb"):
        source = _notebook_source(name)
        assert "repository root" in source
        assert "os.path.join(os.getcwd(), '..')" not in source
        assert "../checkpoints/final.pth" not in source
        assert "REPO_ROOT" in source
        assert "checkpoints" in source
