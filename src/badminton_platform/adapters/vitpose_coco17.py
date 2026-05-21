from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SPORT_HPS_ROOT = Path("/home/gang/gang_study/Python_code_manage/Badmintion/SportHPS/GVHMR")
SPORT_HPS_CHECKPOINT = SPORT_HPS_ROOT / "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth"
LOCAL_CHECKPOINT = Path("models/vitpose/vitpose-h-multi-coco.pth")


@dataclass(frozen=True)
class VitPoseConfig:
    checkpoint: Path = LOCAL_CHECKPOINT
    sport_hps_root: Path = SPORT_HPS_ROOT
    device: str = "cuda"
    img_ds: float = 0.5


def ensure_local_checkpoint(
    *,
    source: Path = SPORT_HPS_CHECKPOINT,
    destination: Path = LOCAL_CHECKPOINT,
    prefer_symlink: bool = True,
) -> Path:
    if destination.exists():
        return destination
    if not source.exists():
        raise FileNotFoundError(f"ViTPose checkpoint not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if prefer_symlink:
        destination.symlink_to(source)
    else:
        import shutil

        shutil.copy2(source, destination)
    return destination


def load_sporthps_vitpose(config: VitPoseConfig | None = None) -> Any:
    cfg = config or VitPoseConfig()
    ensure_local_checkpoint(destination=cfg.checkpoint)
    root = cfg.sport_hps_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = _load_vitpose_module(root)
    cwd = Path.cwd()
    try:
        os.chdir(root)
        return module.VitPoseExtractor(tqdm_leave=False)
    finally:
        os.chdir(cwd)


def _load_vitpose_module(root: Path) -> Any:
    module_name = "hmr4d.utils.preproc.vitpose"
    if module_name in sys.modules:
        return sys.modules[module_name]
    preproc_dir = root / "hmr4d/utils/preproc"
    package_name = "hmr4d.utils.preproc"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(preproc_dir)]  # type: ignore[attr-defined]
        sys.modules[package_name] = package
    vitfeat_name = "hmr4d.utils.preproc.vitfeat_extractor"
    if vitfeat_name not in sys.modules:
        vitfeat_stub = types.ModuleType(vitfeat_name)

        def _missing_get_batch(*_: Any, **__: Any) -> Any:
            raise RuntimeError("SportHPS vitfeat_extractor is not loaded; pass preprocessed tensors to VitPoseExtractor.extract.")

        vitfeat_stub.get_batch = _missing_get_batch  # type: ignore[attr-defined]
        sys.modules[vitfeat_name] = vitfeat_stub
    geo_transform_name = "hmr4d.utils.geo_transform"
    if geo_transform_name not in sys.modules:
        geo_transform_stub = types.ModuleType(geo_transform_name)

        def _unused_cvt_p2d_from_pm1_to_i(*_: Any, **__: Any) -> Any:
            raise RuntimeError("cvt_p2d_from_pm1_to_i is unavailable in the lightweight ViTPose adapter path.")

        geo_transform_stub.cvt_p2d_from_pm1_to_i = _unused_cvt_p2d_from_pm1_to_i  # type: ignore[attr-defined]
        sys.modules[geo_transform_name] = geo_transform_stub
    geo_package_name = "hmr4d.utils.geo"
    if geo_package_name not in sys.modules:
        geo_package = types.ModuleType(geo_package_name)
        geo_package.__path__ = [str(root / "hmr4d/utils/geo")]  # type: ignore[attr-defined]
        sys.modules[geo_package_name] = geo_package
    flip_utils_name = "hmr4d.utils.geo.flip_utils"
    if flip_utils_name not in sys.modules:
        flip_utils_stub = types.ModuleType(flip_utils_name)

        def _flip_heatmap_coco17(output_flipped: Any) -> Any:
            shape_ori = output_flipped.shape
            channels = 1
            output_flipped = output_flipped.reshape(shape_ori[0], -1, channels, shape_ori[2], shape_ori[3])
            output_flipped_back = output_flipped.clone()
            for left, right in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
                output_flipped_back[:, left, ...] = output_flipped[:, right, ...]
                output_flipped_back[:, right, ...] = output_flipped[:, left, ...]
            return output_flipped_back.reshape(shape_ori).flip(3)

        flip_utils_stub.flip_heatmap_coco17 = _flip_heatmap_coco17  # type: ignore[attr-defined]
        sys.modules[flip_utils_name] = flip_utils_stub
    spec = importlib.util.spec_from_file_location(module_name, preproc_dir / "vitpose.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load SportHPS ViTPose module from {preproc_dir / 'vitpose.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def make_full_frame_bboxes(frame_count: int, *, width: float, height: float) -> Any:
    torch = importlib.import_module("torch")
    side = max(float(width), float(height))
    center_x = float(width) / 2.0
    center_y = float(height) / 2.0
    return torch.tensor([[center_x, center_y, side] for _ in range(frame_count)], dtype=torch.float32)


def coco17_pose_to_action_keypoint(vitpose_output: Any, *, width: float, height: float) -> Any:
    np = importlib.import_module("numpy")
    arr = vitpose_output.detach().cpu().numpy() if hasattr(vitpose_output, "detach") else np.asarray(vitpose_output)
    result = arr.astype("float32", copy=True)
    if width > 0:
        result[..., 0] /= float(width)
    if height > 0:
        result[..., 1] /= float(height)
    return result.reshape(1, result.shape[0], 17, 3)


def write_coco17_json(path: Path, keypoint: Any, *, source: str, metadata: dict[str, Any] | None = None) -> None:
    import json

    np = importlib.import_module("numpy")
    arr = keypoint.detach().cpu().numpy() if hasattr(keypoint, "detach") else np.asarray(keypoint)
    payload = {
        "schema": "coco17",
        "shape": list(arr.shape),
        "source": source,
        "keypoint": arr.astype(float).tolist(),
        "metadata": metadata or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
