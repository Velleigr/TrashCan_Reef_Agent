"""Tests for the ReefAgent MCP tools.

Covers, per tool: input validation (bad input is rejected) and output shape
(results conform to the schema, including out-of-range values being caught).
Heavy backends are monkeypatched, so nothing here needs a GPU or Ultralytics.

    pytest test_tools.py -v
"""
import pytest
from pydantic import ValidationError

import tools
from tools import (
    ProfileRequest, TrainRequest, EvalRequest, HardExampleRequest, EnhanceRequest,
    ProfileResult, TrainResult, EvalResult, HardExampleResult, EnhanceResult,
)


def _make_dataset(tmp_path):
    """A tiny YOLO dataset: 3 images, classes crab(x2) + bottle(x1), 1 background."""
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    for i in range(3):
        (root / "images" / "train" / f"img{i}.jpg").write_bytes(b"x")
    (root / "labels" / "train" / "img0.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.3 0.3 0.1 0.1\n")
    (root / "labels" / "train" / "img1.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    (root / "labels" / "train" / "img2.txt").write_text("")  # background
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/train\ntest: images/train\n"
        f"nc: 2\nnames: [crab, bottle]\n")
    return str(root / "data.yaml")


# --- profile_data ---------------------------------------------------------- #
def test_profile_counts(tmp_path):
    r = tools.profile_data(ProfileRequest(data_yaml=_make_dataset(tmp_path), split="train"))
    assert isinstance(r, ProfileResult)
    assert (r.num_images, r.num_background_images, r.num_instances) == (3, 1, 3)
    assert {c.name: c.instances for c in r.classes} == {"crab": 2, "bottle": 1}
    assert r.imbalance_ratio == 2.0
    assert r.rare_classes == []


def test_profile_rare_flag(tmp_path):
    r = tools.profile_data(ProfileRequest(data_yaml=_make_dataset(tmp_path),
                                          split="train", rare_frac=0.6))
    assert r.rare_classes == ["bottle"]  # 1 < 0.6 * 2


def test_profile_bad_split():
    with pytest.raises(ValidationError):
        ProfileRequest(data_yaml="x", split="holdout")


# --- train_detector -------------------------------------------------------- #
def test_train_rejects_unknown_model():
    with pytest.raises(ValidationError):
        TrainRequest(data_yaml="d.yaml", model="resnet.pt")


@pytest.mark.parametrize("epochs", [0, 999])
def test_train_rejects_bad_epochs(epochs):
    with pytest.raises(ValidationError):
        TrainRequest(data_yaml="d.yaml", epochs=epochs)


def test_train_detector_with_fake_backend(monkeypatch):
    def fake(req):
        assert isinstance(req, TrainRequest)
        return {"run_dir": "/runs/run", "weights": "/runs/run/weights/best.pt",
                "epochs_ran": req.epochs, "val_map50": 0.42, "val_map": 0.31}
    monkeypatch.setattr(tools, "TRAIN_BACKEND", fake)
    out = tools.train_detector(TrainRequest(data_yaml="d.yaml", epochs=10))
    assert isinstance(out, TrainResult)
    assert out.epochs_ran == 10 and out.weights.endswith("best.pt")
    assert 0 <= out.val_map50 <= 1


def test_train_result_rejects_out_of_range(monkeypatch):
    monkeypatch.setattr(tools, "TRAIN_BACKEND", lambda req: {
        "run_dir": "d", "weights": "w", "epochs_ran": 1, "val_map50": 1.5, "val_map": 0.1})
    with pytest.raises(ValidationError):  # output schema catches mAP > 1
        tools.train_detector(TrainRequest(data_yaml="d.yaml"))


# --- evaluate_detector ----------------------------------------------------- #
def test_evaluate_with_fake_backend(monkeypatch):
    monkeypatch.setattr(tools, "EVAL_BACKEND", lambda req: {
        "split": req.split, "map50": 0.5, "map": 0.3, "per_class_map50": {"crab": 0.6}})
    out = tools.evaluate_detector(EvalRequest(weights="w.pt", data_yaml="d.yaml", split="test"))
    assert isinstance(out, EvalResult)
    assert out.split == "test" and out.per_class_map50["crab"] == 0.6


# --- find_hard_examples ---------------------------------------------------- #
def test_hard_examples_ranking(monkeypatch):
    fake = [{"image": "a.jpg", "score": 0.2, "reason": "x"},
            {"image": "b.jpg", "score": 0.9, "reason": "y"},
            {"image": "c.jpg", "score": 0.5, "reason": "z"}]
    monkeypatch.setattr(tools, "INFER_BACKEND", lambda req: fake)
    out = tools.find_hard_examples(HardExampleRequest(weights="w", data_yaml="d", split="val", k=2))
    assert isinstance(out, HardExampleResult)
    assert out.num_considered == 3
    assert [e.image for e in out.examples] == ["b.jpg", "c.jpg"]  # hardest first, top-k


def test_hard_examples_forbids_test_split():
    with pytest.raises(ValidationError):  # held-out set is off-limits by schema
        HardExampleRequest(weights="w", data_yaml="d", split="test")


# --- enhance_images -------------------------------------------------------- #
def test_enhance_clahe(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    img = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    cv2.imwrite(str(src / "a.jpg"), img)
    cv2.imwrite(str(src / "b.png"), img)
    out = tools.enhance_images(EnhanceRequest(src_dir=str(src), dst_dir=str(dst)))
    assert isinstance(out, EnhanceResult)
    assert out.num_processed == 2
    assert (dst / "a.jpg").exists() and (dst / "b.png").exists()


def test_enhance_rejects_bad_clip():
    with pytest.raises(ValidationError):
        EnhanceRequest(src_dir="s", dst_dir="d", clip_limit=0)
