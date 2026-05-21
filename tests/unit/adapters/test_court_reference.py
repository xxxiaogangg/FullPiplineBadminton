from __future__ import annotations

import json

from badminton_platform.adapters.court_reference import run_court_reference
from badminton_platform.contracts import FrameObservation, Provenance


PROVENANCE = Provenance(producer="test_visual")


def test_solo_reference_json_populates_observation_court(tmp_path):
    reference = tmp_path / "court_reference.json"
    reference.write_text(
        json.dumps(
            {
                "frame": 42,
                "image_shape": [720, 1280],
                "court_info": [
                    [100, 100],
                    [1180, 100],
                    [160, 360],
                    [1120, 360],
                    [220, 680],
                    [1060, 680],
                ],
                "net_info": [
                    [140, 340],
                    [1140, 340],
                    [150, 360],
                    [1130, 360],
                ],
            }
        ),
        encoding="utf-8",
    )
    observations = [_observation(0), _observation(1)]

    result = run_court_reference(observations, reference)

    assert result.summary["court_reference_status"] == "ok"
    assert result.summary["court_reference_count"] == 2
    assert result.summary["court_reference_source"] == "solo_reference_v0"
    assert result.summary["court_reference_confidence"] == 1.0
    assert result.summary["court_reference_homography_confidence"] == 1.0
    assert result.summary["court_reference_id"].startswith("court_ref_")
    for observation in result.observations:
        assert observation.court is not None
        assert observation.court["schema"] == "solo_reference_v0"
        assert observation.court["source"] == "solo_reference_v0"
        assert observation.court["frame"] == 42
        assert observation.court["court_reference_id"] == result.summary["court_reference_id"]
        assert observation.court["reference_strategy"] == "reference_file"
        assert observation.court["sample_frames"] == [42]
        assert observation.court["success_frames"] == [42]
        assert observation.court["confidence"] == 1.0
        assert len(observation.court["homography"]) == 3
        assert observation.court["homography_confidence"] == 1.0
        assert observation.court["court_info"][0] == [100.0, 100.0]
        assert observation.court["net_info"][-1] == [1130.0, 360.0]
        assert observation.court["image_shape"] == [720, 1280]
        assert len(observation.court["grid_points"]) == 35
        assert observation.court["provenance"]["method_id"] == "solo_reference_v0"


def _observation(frame_index: int) -> FrameObservation:
    return FrameObservation(
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        confidence=0.8,
        provenance=PROVENANCE,
    )
