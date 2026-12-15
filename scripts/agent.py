"""ReefAgent — LangGraph workflow.

A structured agent that turns a natural-language request into a reproducible
detection experiment:

    understand -> approve -> baseline -> diagnose -> refine -> (loop) -> finalize

The graph owns the rigor (round budget, the held-out test is evaluated once at
the very end). The LLM is used only where judgement matters — turning the
request into a validated plan, and diagnosing weaknesses to choose a data
strategy. Tools are called through MCP (see `load_mcp_tools`).

The LLM is any OpenAI-compatible endpoint, chosen by env vars, so the same code
runs against local Qwen (Ollama) on Kaggle or hosted Gemini while developing:

    REEF_MODEL e.g. "qwen3:4b"  or  "gemini-2.5-flash"
    OPENAI_BASE_URL e.g. "http://localhost:11434/v1"
    OPENAI_API_KEY "ollama" for local, real key for hosted
    REEF_AUTO_APPROVE "1" to skip the human gate (for unattended runs)
"""
from __future__ import annotations

import inspect
import json
import os
import re
from pathlib import Path
from typing import Literal, TypedDict

import yaml
from pydantic import BaseModel, Field, field_validator

ALLOWED_MODELS = {"yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov12n.pt", "yolov12s.pt"}


# --------------------------------------------------------------------------- #
# Plan + state
# --------------------------------------------------------------------------- #
class ExperimentPlan(BaseModel):
    model: str = "yolo11n.pt"
    epochs: int = Field(20, ge=5, le=100)
    target_map50: float = Field(0.5, ge=0, le=1)
    max_rounds: int = Field(2, ge=1, le=5)

    @field_validator("model")
    @classmethod
    def _known(cls, v: str) -> str:
        return v if v in ALLOWED_MODELS else "yolo11n.pt"  # fall back, never crash on a bad guess


class AgentState(TypedDict, total=False):
    request: str
    data_yaml: str
    plan: dict
    approved: bool
    baseline_map: float
    best_map: float
    best_weights: str
    rounds_done: int
    history: list
    decision: str
    report: str


# --------------------------------------------------------------------------- #
# LLM: OpenAI-compatible, env-driven, with tolerant JSON parsing
# --------------------------------------------------------------------------- #
def make_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.environ.get("REEF_MODEL", "qwen3:4b"),
        base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
        temperature=0,
    )


def _json_from(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply, tolerating code fences / chatter."""
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in LLM output: {text[:200]!r}")
    return json.loads(m.group(0))


def propose_plan(llm, request: str) -> ExperimentPlan:
    """Ask the LLM for an experiment plan; always return a valid one."""
    prompt = (
        "You plan an object-detection experiment. Reply with ONLY a JSON object:\n"
        '{"model": <one of ' + str(sorted(ALLOWED_MODELS)) + '>, '
        '"epochs": <5-100 int>, "target_map50": <0-1 float>, "max_rounds": <1-5 int>}\n\n'
        f"Request: {request}"
    )
    try:
        return ExperimentPlan(**_json_from(llm.invoke(prompt).content))
    except Exception:
        return ExperimentPlan()  # robust default if a small model fumbles the format


def diagnose_strategy(llm, profile: dict, metrics: dict, hard: dict) -> dict:
    """Given evidence, let the LLM choose the next data strategy."""
    prompt = (
        "You improve an underwater object detector. Based on the evidence, choose ONE action.\n"
        'Reply with ONLY: {"action": "enhance" | "stop", "rationale": "<one sentence>"}\n'
        '- "enhance": apply CLAHE contrast enhancement to training images, then retrain '
        "(good when images are low-contrast / murky).\n"
        '- "stop": the model is good enough or further data work is unlikely to help.\n\n'
        f"val mAP50={metrics.get('map50')}, rare_classes={profile.get('rare_classes')}, "
        f"hardest_examples={len(hard.get('examples', []))}"
    )
    try:
        out = _json_from(llm.invoke(prompt).content)
        action = out.get("action", "stop")
        return {"action": action if action in {"enhance", "stop"} else "stop",
                "rationale": str(out.get("rationale", ""))[:200]}
    except Exception:
        return {"action": "stop", "rationale": "diagnosis failed; stopping safely"}


# --------------------------------------------------------------------------- #
# Pure decision logic (unit-tested without any heavy deps)
# --------------------------------------------------------------------------- #
def route_after_approve(state: AgentState) -> Literal["baseline", "end"]:
    return "baseline" if state.get("approved") else "end"


def route_after_diagnose(state: AgentState) -> Literal["refine", "finalize"]:
    return "refine" if state.get("decision") == "enhance" else "finalize"


def route_after_refine(state: AgentState) -> Literal["diagnose", "finalize"]:
    plan = state["plan"]
    if state["rounds_done"] >= plan["max_rounds"]:
        return "finalize"
    if state["best_map"] >= plan["target_map50"]:
        return "finalize"
    last = state["history"][-1]["val_map50"] if state["history"] else 0.0
    # stop if the latest round did not beat the baseline (no sign enhancement helps)
    return "diagnose" if last > state["baseline_map"] else "finalize"


def update_best(best_map, best_weights, new_map, new_weights):
    return (new_map, new_weights) if new_map > best_map else (best_map, best_weights)


def _enhanced_yaml(orig_yaml: str, enhanced_train_dir: str) -> str:
    """Write a data.yaml whose train split points at enhanced images; val/test unchanged."""
    data = yaml.safe_load(Path(orig_yaml).read_text())
    data = dict(data)
    data["path"] = str(Path(enhanced_train_dir).parent.parent)  # <root>/images/train -> <root>
    data["train"] = str(Path(enhanced_train_dir).relative_to(data["path"]))
    out = Path(orig_yaml).with_name("data_enhanced.yaml")
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(out)


def _train_images_dir(data_yaml: str) -> str:
    data = yaml.safe_load(Path(data_yaml).read_text())
    return str((Path(data.get("path", ".")) / data["train"]).resolve())


# --------------------------------------------------------------------------- #
# Tool-call shim: works with MCP tool objects and with plain callables (tests)
# --------------------------------------------------------------------------- #
async def call_tool(tools, name, **kwargs):
    t = tools[name]
    if hasattr(t, "ainvoke"):
        return await t.ainvoke(kwargs)
    res = t(**kwargs)
    return await res if inspect.isawaitable(res) else res


async def load_mcp_tools(server="tools.py"):
    """Spawn the MCP server over stdio and return {tool_name: tool}."""
    import sys
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient(
        {"reef": {"command": "sys.executable", "args": [server], "transport": "stdio"}})
    return {t.name: t for t in await client.get_tools()}


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
def build_graph(llm, tools):
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver

    async def understand(state: AgentState):
        return {"plan": propose_plan(llm, state["request"]).model_dump()}

    async def human_approve(state: AgentState):
        if os.environ.get("REEF_AUTO_APPROVE") == "1":
            return {"approved": True}
        from langgraph.types import interrupt
        answer = interrupt({"review_plan": state["plan"]})
        return {"approved": str(answer).strip().lower().startswith("a")}

    async def baseline(state: AgentState):
        p = state["plan"]
        tr = await call_tool(tools, "train", data_yaml=state["data_yaml"],
                             model=p["model"], epochs=p["epochs"], run_name="baseline")
        ev = await call_tool(tools, "evaluate", weights=tr["weights"],
                             data_yaml=state["data_yaml"], split="val")
        return {"baseline_map": ev["map50"], "best_map": ev["map50"],
                "best_weights": tr["weights"], "rounds_done": 0, "history": []}

    async def diagnose(state: AgentState):
        prof = await call_tool(tools, "profile", data_yaml=state["data_yaml"], split="train")
        ev = await call_tool(tools, "evaluate", weights=state["best_weights"],
                             data_yaml=state["data_yaml"], split="val")
        hard = await call_tool(tools, "hard_examples", weights=state["best_weights"],
                               data_yaml=state["data_yaml"], split="val", k=20)
        return {"decision": diagnose_strategy(llm, prof, ev, hard)["action"]}

    async def refine(state: AgentState):
        n = state["rounds_done"] + 1
        src = _train_images_dir(state["data_yaml"])
        dst = str(Path(src).parent.parent / f"images_enhanced_r{n}" / "train")
        await call_tool(tools, "enhance", src_dir=src, dst_dir=dst)
        enh_yaml = _enhanced_yaml(state["data_yaml"], dst)
        p = state["plan"]
        tr = await call_tool(tools, "train", data_yaml=enh_yaml,
                             model=p["model"], epochs=p["epochs"], run_name=f"round{n}")
        ev = await call_tool(tools, "evaluate", weights=tr["weights"],
                             data_yaml=state["data_yaml"], split="val")
        best_map, best_w = update_best(state["best_map"], state["best_weights"],
                                       ev["map50"], tr["weights"])
        history = state["history"] + [{"round": n, "action": "enhance", "val_map50": ev["map50"]}]
        return {"rounds_done": n, "best_map": best_map, "best_weights": best_w, "history": history}

    async def finalize(state: AgentState):
        test = await call_tool(tools, "evaluate", weights=state["best_weights"],
                               data_yaml=state["data_yaml"], split="test")  # the one test run
        lines = [
            "# ReefAgent report", "",
            f"Request: {state['request']}",
            f"Plan: {state['plan']}", "",
            f"Baseline val mAP50: {state['baseline_map']:.4f}",
        ]
        for h in state["history"]:
            lines.append(f"Round {h['round']} ({h['action']}): val mAP50 {h['val_map50']:.4f}")
        lines += ["",
                  f"Best val mAP50: {state['best_map']:.4f}",
                  f"HELD-OUT test mAP50: {test['map50']:.4f}  (mAP50-95 {test['map']:.4f})",
                  f"Best weights: {state['best_weights']}"]
        return {"report": "\n".join(lines)}

    g = StateGraph(AgentState)
    for name, fn in [("understand", understand), ("human_approve", human_approve),
                     ("baseline", baseline), ("diagnose", diagnose),
                     ("refine", refine), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "understand")
    g.add_edge("understand", "human_approve")
    g.add_conditional_edges("human_approve", route_after_approve,
                            {"baseline": "baseline", "end": END})
    g.add_edge("baseline", "diagnose")
    g.add_conditional_edges("diagnose", route_after_diagnose,
                            {"refine": "refine", "finalize": "finalize"})
    g.add_conditional_edges("refine", route_after_refine,
                            {"diagnose": "diagnose", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())