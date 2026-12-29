import json
import subprocess
import sys
from pathlib import Path


def test_prepare_is_repeatable_and_split(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_demo_data.py"
    command = [sys.executable, str(script), "--output", str(tmp_path)]
    subprocess.run(command, check=True)
    manifest = tmp_path / "manifest.json"
    first = json.loads(manifest.read_text(encoding="utf-8"))
    subprocess.run(command, check=True)
    second = json.loads(manifest.read_text(encoding="utf-8"))
    assert first == second
    hashes = {split: {row["sha256"] for row in first["images"] if row["split"] == split}
              for split in ("train", "validation")}
    assert len(hashes["train"]) == 6
    assert len(hashes["validation"]) == 4
    assert not hashes["train"] & hashes["validation"]
