import csv
import json
import sys

import pytest

from shirabe import CHECKPOINT_DIR, MODEL_NAME
from shirabe.cli import build_dataset, generate
from shirabe.dataset_index import build_dataset_index


def test_manifest_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "pulse.wav").touch()
    (data / "chart.aff").write_text(
        "AudioOffset:0\n-\ntiming(0,120.00,4.00);\n(500,1);\nhold(1000,2000,2);\n",
        encoding="utf-8",
    )
    manifest = data / "charts.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["song_id", "diff_class", "chart_constant", "chart_path", "audio_path"])
        for song in ("a", "b", "c"):
            for diff in (1, 2):
                writer.writerow([song, diff, 9.5, "chart.aff", "pulse.wav"])

    monkeypatch.setattr(sys, "argv", ["shirabe-build-dataset"])
    build_dataset.main()
    processed = data / "processed"
    rows = [json.loads(line) for line in (processed / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    for song in ("a", "b", "c"):
        assert len({row["split"] for row in rows if row["song_id"] == song}) == 1
    report = json.loads((processed / "roundtrip_report.json").read_text())
    assert report["reparse_ok"] == 6
    assert report["coord_err_x"] is None
    assert report["coord_err_y"] is None

    with manifest.open("a", encoding="utf-8") as file:
        file.write("a,1,9.5,chart.aff,pulse.wav\n")
    with pytest.raises(ValueError, match="duplicate chart a_1"):
        build_dataset_index(manifest)


def test_shirabe_1_1_defaults_and_missing_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pulse.wav").touch()
    args = generate.parse_args(["pulse.wav"])
    assert MODEL_NAME == "Shirabe-1.1"
    assert args.config.is_file()
    assert args.checkpoint == CHECKPOINT_DIR / "placement.pt"
    assert args.planner_checkpoint == CHECKPOINT_DIR / "planner.pt"
    assert args.rhythm_checkpoint == CHECKPOINT_DIR / "rhythm.pt"
    assert (args.planner_stop_bias, args.planner_hold_bias, args.place_temp) == (0.0, 0.0, 0.0)
    with pytest.raises(FileNotFoundError, match="placement.pt"):
        generate.main(["pulse.wav"])
    assert not (tmp_path / "outputs").exists()
