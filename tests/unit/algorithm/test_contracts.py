from badminton_platform.contracts import FrameObservation, Provenance, QualityReport, VideoManifest


def test_contracts_include_status_confidence_and_provenance():
    provenance = Provenance(producer="test")
    video = VideoManifest(
        video_id="sample",
        path="/tmp/sample.mp4",
        confidence=0.5,
        provenance=provenance,
        fps=30.0,
        frame_count=20,
        duration_s=20 / 30,
    )
    observation = FrameObservation(
        frame_index=0,
        timestamp_s=0.0,
        confidence=0.7,
        provenance=provenance,
    )
    report = QualityReport(
        run_id="run_test",
        status="ok",
        confidence=0.8,
        provenance=provenance,
    )

    for model in (video, observation, report):
        data = model.model_dump(mode="json")
        assert data["status"] == "ok"
        assert "confidence" in data
        assert data["provenance"]["producer"] == "test"
        assert data["provenance"]["method_id"] == "test"


def test_contracts_reject_unknown_fields():
    provenance = Provenance(producer="test")

    try:
        FrameObservation(
            frame_index=0,
            timestamp_s=0.0,
            confidence=0.7,
            provenance=provenance,
            unexpected=True,
        )
    except Exception as exc:
        assert "unexpected" in str(exc)
    else:
        raise AssertionError("FrameObservation accepted an unknown field")


def test_frame_observation_rejects_event_semantics():
    provenance = Provenance(producer="test")

    try:
        FrameObservation(
            frame_index=0,
            timestamp_s=0.0,
            confidence=0.7,
            provenance=provenance,
            rally_id="rally_001",
        )
    except Exception as exc:
        assert "rally_id" in str(exc)
    else:
        raise AssertionError("FrameObservation accepted rally semantics")
