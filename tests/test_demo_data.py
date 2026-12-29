from scripts.prepare_demo_data import prepare


def test_prepare_is_repeatable_and_split(tmp_path):
    first = prepare(tmp_path)
    second = prepare(tmp_path)
    assert first == second
    hashes = {split: {row["sha256"] for row in first["images"] if row["split"] == split}
              for split in ("train", "validation")}
    assert len(hashes["train"]) == 6
    assert len(hashes["validation"]) == 4
    assert not hashes["train"] & hashes["validation"]
    assert (tmp_path / "manifest.json").is_file()
