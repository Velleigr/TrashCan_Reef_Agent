"""ReefAgent MCP tools.

A small set of tools an agent uses to run the detection loop: profile the data,
train a detector, evaluate it, find the images it struggles on, and enhance
images before a retrain.

Run the server:   python tools.py
Run the tests:    pytest test_tools.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


@contextlib.contextmanager
def _quiet_stdout():
    """Send stdout to stderr for the duration of a block.

    The MCP stdio transport uses stdout for JSON-RPC. Ultralytics prints its
    training logs to stdout, which would corrupt the protocol — so we point
    fd 1 at fd 2 while the library runs, then restore it.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)

ALLOWED_MODELS = {
    "yolo11n.pt", "yolo11s.pt", "yolo11m.pt",
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt",
}
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class ProfileRequest(BaseModel):
    data_yaml: str = Field(..., description="Path to the YOLO data.yaml")
    split: Literal["train", "val", "test"] = "train"
    rare_frac: float = Field(0.10, gt=0, le=1,
                             description="A class is 'rare' below this fraction of the largest class")


class ClassStat(BaseModel):
    name: str
    instances: int


class ProfileResult(BaseModel):
    split: str
    num_images: int
    num_background_images: int
    num_instances: int
    classes: list[ClassStat]
    rare_classes: list[str]
    imbalance_ratio: float


class TrainRequest(BaseModel):
    data_yaml: str
    model: str = "yolo11s.pt"
    epochs: int = Field(50, ge=1, le=300)
    imgsz: int = Field(640, ge=64, le=1536)
    batch: int = Field(16, ge=1, le=128)
    run_name: str = "run"

    @field_validator("model")
    @classmethod
    def _known_model(cls, v: str) -> str:
        if v not in ALLOWED_MODELS:
            raise ValueError(f"model must be one of {sorted(ALLOWED_MODELS)}")
        return v


class TrainResult(BaseModel):
    run_dir: str
    weights: str
    epochs_ran: int
    val_map50: float = Field(..., ge=0, le=1)
    val_map: float = Field(..., ge=0, le=1)


class EvalRequest(BaseModel):
    weights: str
    data_yaml: str
    split: Literal["val", "test"] = "val"


class EvalResult(BaseModel):
    split: str
    map50: float = Field(..., ge=0, le=1)
    map: float = Field(..., ge=0, le=1)
    per_class_map50: dict[str, float]


class HardExampleRequest(BaseModel):
    weights: str
    data_yaml: str
    # test is intentionally excluded: the agent must never mine the held-out set.
    split: Literal["train", "val"] = "val"
    k: int = Field(20, ge=1, le=500)


class HardExample(BaseModel):
    image: str
    score: float = Field(..., description="Higher = harder for the current model")
    reason: str


class HardExampleResult(BaseModel):
    split: str
    num_considered: int
    examples: list[HardExample]


class EnhanceRequest(BaseModel):
    src_dir: str
    dst_dir: str
    method: Literal["clahe"] = "clahe"
    clip_limit: float = Field(2.0, gt=0, le=40)
    tile: int = Field(8, ge=1, le=64)


class EnhanceResult(BaseModel):
    method: str
    num_processed: int
    dst_dir: str


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_yaml(path: str) -> dict:
    import yaml  # light dep, imported here to keep the top clean
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a valid data.yaml")
    return data


def _names_list(data: dict) -> list[str]:
    names = data.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    if isinstance(names, list):
        return list(names)
    raise ValueError("data.yaml has no 'names'")


def _split_dirs(data: dict, split: str) -> tuple[Path, Path]:
    """Return (images_dir, labels_dir) for a split, honoring data.yaml's layout."""
    root = Path(data.get("path", "."))
    rel = data.get(split)
    if rel is None:
        raise ValueError(f"data.yaml has no '{split}' split")
    img_dir = (root / rel).resolve()
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    return img_dir, lbl_dir


# --------------------------------------------------------------------------- #
# Core logic (pure / testable) + injectable heavy backends
# --------------------------------------------------------------------------- #
def profile_data(req: ProfileRequest) -> ProfileResult:
    data = _load_yaml(req.data_yaml)
    names = _names_list(data)
    img_dir, lbl_dir = _split_dirs(data, req.split)

    num_images = sum(1 for p in img_dir.iterdir() if p.suffix.lower() in IMG_SUFFIXES) \
        if img_dir.is_dir() else 0

    counts = [0] * len(names)
    background = 0
    for txt in (lbl_dir.glob("*.txt") if lbl_dir.is_dir() else []):
        lines = [l for l in txt.read_text().splitlines() if l.strip()]
        if not lines:
            background += 1
            continue
        for l in lines:
            cls = int(l.split()[0])
            if 0 <= cls < len(counts):
                counts[cls] += 1

    top = max(counts) if counts else 0
    rare = [names[i] for i, c in enumerate(counts) if c < req.rare_frac * top] if top else list(names)
    lo = min((c for c in counts if c > 0), default=1)
    imbalance = top / lo if lo else float(top)

    return ProfileResult(
        split=req.split,
        num_images=num_images,
        num_background_images=background,
        num_instances=sum(counts),
        classes=[ClassStat(name=n, instances=c) for n, c in zip(names, counts)],
        rare_classes=rare,
        imbalance_ratio=round(imbalance, 2),
    )


def _real_train(req: TrainRequest) -> dict:
    from ultralytics import YOLO
    with _quiet_stdout():  # keep training logs off the MCP stdout channel
        model = YOLO(req.model)
        res = model.train(data=req.data_yaml, epochs=req.epochs, imgsz=req.imgsz,
                          batch=req.batch, name=req.run_name, deterministic=True,
                          plots=True, verbose=False)
        val = model.val(data=req.data_yaml, split="val", verbose=False)
    run_dir = Path(res.save_dir)
    return {
        "run_dir": str(run_dir),
        "weights": str(run_dir / "weights" / "best.pt"),
        "epochs_ran": req.epochs,
        "val_map50": float(val.box.map50),
        "val_map": float(val.box.map),
    }


def _real_eval(req: EvalRequest) -> dict:
    from ultralytics import YOLO
    with _quiet_stdout():
        model = YOLO(req.weights)
        m = model.val(data=req.data_yaml, split=req.split, verbose=False)
    names = m.names.values() if hasattr(m, "names") else []
    per_class = {n: float(v) for n, v in zip(names, getattr(m.box, "maps", []))}
    return {"split": req.split, "map50": float(m.box.map50),
            "map": float(m.box.map), "per_class_map50": per_class}


def _real_infer(req: HardExampleRequest) -> list[dict]:
    """Score each image by how uncertain the model is on it (lower conf = harder)."""
    from ultralytics import YOLO
    data = _load_yaml(req.data_yaml)
    img_dir, _ = _split_dirs(data, req.split)
    stats = []
    with _quiet_stdout():
        model = YOLO(req.weights)
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMG_SUFFIXES:
                continue
            r = model.predict(str(p), verbose=False)[0]
            confs = r.boxes.conf.tolist() if r.boxes is not None else []
            if not confs:
                stats.append({"image": str(p), "score": 1.0, "reason": "no detections"})
            else:
                mean_c = sum(confs) / len(confs)
                stats.append({"image": str(p), "score": round(1 - mean_c, 4),
                              "reason": f"mean confidence {mean_c:.2f}"})
    return stats


# backends the agent-facing functions call; tests monkeypatch these.
TRAIN_BACKEND = _real_train
EVAL_BACKEND = _real_eval
INFER_BACKEND = _real_infer


def train_detector(req: TrainRequest) -> TrainResult:
    return TrainResult(**TRAIN_BACKEND(req))


def evaluate_detector(req: EvalRequest) -> EvalResult:
    return EvalResult(**EVAL_BACKEND(req))


def find_hard_examples(req: HardExampleRequest) -> HardExampleResult:
    stats = INFER_BACKEND(req)
    ranked = sorted(stats, key=lambda s: s["score"], reverse=True)[: req.k]
    return HardExampleResult(
        split=req.split,
        num_considered=len(stats),
        examples=[HardExample(**s) for s in ranked],
    )


def enhance_images(req: EnhanceRequest) -> EnhanceResult:
    import cv2  # lazy: only needed when actually enhancing
    src, dst = Path(req.src_dir), Path(req.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=req.clip_limit, tileGridSize=(req.tile, req.tile))
    n = 0
    for p in sorted(src.iterdir()):
        if p.suffix.lower() not in IMG_SUFFIXES:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        cv2.imwrite(str(dst / p.name), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        n += 1
    return EnhanceResult(method=req.method, num_processed=n, dst_dir=str(dst))


# --------------------------------------------------------------------------- #
# MCP server (imported lazily so tests don't need the mcp package)
# --------------------------------------------------------------------------- #
def build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("reef-agent")

    @mcp.tool()
    def profile(data_yaml: str, split: str = "train", rare_frac: float = 0.10) -> dict:
        """Count images and per-class instances for a split; flag rare classes and imbalance."""
        return profile_data(ProfileRequest(data_yaml=data_yaml, split=split, rare_frac=rare_frac)).model_dump()

    @mcp.tool()
    def train(data_yaml: str, model: str = "yolo11s.pt", epochs: int = 50,
              imgsz: int = 640, batch: int = 16, run_name: str = "run") -> dict:
        """Train a YOLO detector and return its weights path and validation mAP."""
        return train_detector(TrainRequest(data_yaml=data_yaml, model=model, epochs=epochs,
                                           imgsz=imgsz, batch=batch, run_name=run_name)).model_dump()

    @mcp.tool()
    def evaluate(weights: str, data_yaml: str, split: str = "val") -> dict:
        """Evaluate trained weights on val or test; return overall and per-class mAP50."""
        return evaluate_detector(EvalRequest(weights=weights, data_yaml=data_yaml, split=split)).model_dump()

    @mcp.tool()
    def hard_examples(weights: str, data_yaml: str, split: str = "val", k: int = 20) -> dict:
        """Return the k images the current model is most uncertain on (train/val only)."""
        return find_hard_examples(HardExampleRequest(weights=weights, data_yaml=data_yaml,
                                                     split=split, k=k)).model_dump()

    @mcp.tool()
    def enhance(src_dir: str, dst_dir: str, clip_limit: float = 2.0, tile: int = 8) -> dict:
        """Apply CLAHE contrast enhancement to a folder of images."""
        return enhance_images(EnhanceRequest(src_dir=src_dir, dst_dir=dst_dir,
                                             clip_limit=clip_limit, tile=tile)).model_dump()

    return mcp


if __name__ == "__main__":
    build_server().run()