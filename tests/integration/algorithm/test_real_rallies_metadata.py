import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
METADATA = ROOT / "tests" / "fixtures" / "media" / "real_rallies" / "metadata.json"


def test_real_rallies_metadata_is_readable_without_mp4_dependency():
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    assert metadata["fps"] == 30.0
    assert len(metadata["clips"]) == 10
    assert [clip["index"] for clip in metadata["clips"]] == list(range(1, 11))
    assert all(clip["file"].endswith(".mp4") for clip in metadata["clips"])
