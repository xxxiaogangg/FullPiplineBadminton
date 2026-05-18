from datetime import datetime, timezone

from badminton_platform.contracts import Provenance, RunManifest
from badminton_platform.storage import ARTIFACT_PATHS, RunStorage


def test_run_storage_creates_stable_artifact_directories(tmp_path):
    storage = RunStorage(tmp_path, run_id="run_fixed")
    storage.create()

    assert storage.run_dir == tmp_path / "run_fixed"
    for relative in ARTIFACT_PATHS.values():
        assert (storage.run_dir / relative).parent.exists()


def test_run_manifest_round_trip(tmp_path):
    storage = RunStorage(tmp_path, run_id="run_fixed")
    storage.create()
    manifest = RunManifest(
        run_id="run_fixed",
        status="pending",
        confidence=0.0,
        provenance=Provenance(producer="test"),
        video_path="/tmp/video.mp4",
        config_path="configs/pipelines/baseline_fake.yaml",
        runs_dir=str(tmp_path),
        started_at=datetime.now(timezone.utc),
    )

    storage.write_run_manifest(manifest)

    text = (storage.run_dir / "run_manifest.json").read_text(encoding="utf-8")
    assert '"run_id": "run_fixed"' in text
    assert '"status": "pending"' in text
