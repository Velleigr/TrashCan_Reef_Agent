"""Tests for the ReefAgent workflow.

The pure routing / plan logic is tested directly. The full graph is run
end-to-end with a fake LLM and fake tools (no GPU, no network, no real MCP),
which also proves the held-out test split is evaluated exactly once.

    pytest test_agent.py -v
"""
import asyncio

import pytest

import agent
from agent import (
    ExperimentPlan, route_after_approve, route_after_diagnose,
    route_after_refine, update_best, propose_plan, diagnose_strategy,
)


# --- plan validation ------------------------------------------------------- #
def test_plan_defaults_on_bad_model():
    assert ExperimentPlan(model="resnet.pt").model == "yolo11n.pt"


@pytest.mark.parametrize("epochs", [3, 500])
def test_plan_rejects_bad_epochs(epochs):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ExperimentPlan(epochs=epochs)


# --- routing --------------------------------------------------------------- #
def test_route_after_approve():
    assert route_after_approve({"approved": True}) == "baseline"
    assert route_after_approve({"approved": False}) == "end"
    assert route_after_approve({}) == "end"


def test_route_after_diagnose():
    assert route_after_diagnose({"decision": "enhance"}) == "refine"
    assert route_after_diagnose({"decision": "stop"}) == "finalize"


def test_route_after_refine_budget_exhausted():
    s = {"plan": {"max_rounds": 1, "target_map50": 0.9}, "rounds_done": 1,
         "best_map": 0.4, "baseline_map": 0.3, "history": [{"val_map50": 0.4}]}
    assert route_after_refine(s) == "finalize"


def test_route_after_refine_target_hit():
    s = {"plan": {"max_rounds": 3, "target_map50": 0.5}, "rounds_done": 1,
         "best_map": 0.55, "baseline_map": 0.3, "history": [{"val_map50": 0.55}]}
    assert route_after_refine(s) == "finalize"


def test_route_after_refine_improved_continues():
    s = {"plan": {"max_rounds": 3, "target_map50": 0.9}, "rounds_done": 1,
         "best_map": 0.4, "baseline_map": 0.3, "history": [{"val_map50": 0.4}]}
    assert route_after_refine(s) == "diagnose"


def test_route_after_refine_no_improvement_stops():
    s = {"plan": {"max_rounds": 3, "target_map50": 0.9}, "rounds_done": 1,
         "best_map": 0.3, "baseline_map": 0.3, "history": [{"val_map50": 0.28}]}
    assert route_after_refine(s) == "finalize"


def test_update_best():
    assert update_best(0.4, "a.pt", 0.5, "b.pt") == (0.5, "b.pt")
    assert update_best(0.6, "a.pt", 0.5, "b.pt") == (0.6, "a.pt")


# --- LLM helpers with a fake model ----------------------------------------- #
class _Msg:
    def __init__(self, content): self.content = content


class FakeLLM:
    """Returns canned JSON based on which prompt it sees."""
    def invoke(self, prompt):
        if "plan an object-detection" in prompt:
            return _Msg('{"model": "yolo11n.pt", "epochs": 10, "target_map50": 0.9, "max_rounds": 1}')
        if "improve an underwater" in prompt:
            return _Msg('```json\n{"action": "enhance", "rationale": "murky, low contrast"}\n```')
        return _Msg("garbage")


def test_propose_plan_parses_fake():
    p = propose_plan(FakeLLM(), "train a detector")
    assert p.epochs == 10 and p.max_rounds == 1


def test_propose_plan_defaults_on_garbage():
    class Bad:
        def invoke(self, prompt): return _Msg("sorry I cannot")
    assert propose_plan(Bad(), "x").model == "yolo11n.pt"


def test_diagnose_parses_fenced_json():
    out = diagnose_strategy(FakeLLM(), {"rare_classes": []}, {"map50": 0.3}, {"examples": []})
    assert out["action"] == "enhance"


# --- full graph with fakes ------------------------------------------------- #
def _tiny_yaml(tmp_path):
    root = tmp_path / "ds"
    (root / "images" / "train").mkdir(parents=True)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/train\ntest: images/train\n"
        f"nc: 1\nnames: [trash]\n")
    return str(root / "data.yaml")


def test_graph_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("langgraph")
    monkeypatch.setenv("REEF_AUTO_APPROVE", "1")

    calls = {"train": 0, "eval_splits": []}

    def train(**k):
        calls["train"] += 1
        return {"weights": f"/runs/{k['run_name']}/best.pt"}

    def evaluate(**k):
        calls["eval_splits"].append(k["split"])
        # enhanced rounds score a bit higher so the loop shows improvement
        base = 0.30 if "enhanced" not in k["data_yaml"] else 0.45
        return {"map50": base, "map": base - 0.1, "per_class_map50": {"trash": base}}

    tools = {
        "train": train,
        "evaluate": evaluate,
        "profile": lambda **k: {"rare_classes": ["trash_cup"]},
        "hard_examples": lambda **k: {"examples": [{"image": "a", "score": 1.0, "reason": "x"}]},
        "enhance": lambda **k: {"dst_dir": k["dst_dir"], "num_processed": 1},
    }

    graph = agent.build_graph(FakeLLM(), tools)
    state = {"request": "improve underwater detection", "data_yaml": _tiny_yaml(tmp_path)}
    cfg = {"configurable": {"thread_id": "t1"}}
    out = asyncio.run(graph.ainvoke(state, cfg))

    assert "ReefAgent report" in out["report"]
    assert "HELD-OUT test mAP50" in out["report"]
    # the held-out test set must be evaluated exactly once
    assert calls["eval_splits"].count("test") == 1
    # baseline + one enhanced round
    assert calls["train"] == 2