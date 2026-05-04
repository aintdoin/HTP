from __future__ import annotations

import argparse
import json
import os
import pickle
import pickletools
import sys
import time
from pathlib import Path
from typing import Iterable, List

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable, **_: object):
        return iterable

TRAVELPLANNER_ROOT = Path(__file__).resolve().parents[2]
if str(TRAVELPLANNER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAVELPLANNER_ROOT))

from agents.prompts import (  # noqa: E402
    cot_planner_agent_prompt,
    planner_agent_prompt,
    react_planner_agent_prompt,
    react_reflect_planner_agent_prompt,
    reflect_prompt,
)
from tools.planner.apis import HTPlanner, Planner, ReactPlanner, ReactReflectPlanner  # noqa: E402


def load_dataset_split(set_type: str) -> List[dict]:
    path_map = {
        "train": TRAVELPLANNER_ROOT / "train_data.pkl",
        "validation": TRAVELPLANNER_ROOT / "validation_data.pkl",
        "test": TRAVELPLANNER_ROOT / "test_data.pkl",
    }
    if set_type not in path_map:
        raise ValueError(f"Unknown set_type {set_type!r}; expected one of {sorted(path_map)}")
    try:
        with open(path_map[set_type], "rb") as handle:
            data = pickle.load(handle)
    except ModuleNotFoundError as exc:
        if exc.name == "datasets":
            hint = _dataset_pickle_hint(path_map[set_type])
            raise RuntimeError(
                f"{path_map[set_type]} was pickled as a HuggingFace Dataset and cannot be loaded "
                "without the optional 'datasets' package. Install travelplanner/requirements.txt "
                f"or regenerate this split as a plain list pickle. {hint}"
            ) from exc
        raise
    if hasattr(data, "to_list"):
        return data.to_list()
    return list(data)


def _dataset_pickle_hint(path: Path) -> str:
    try:
        with open(path, "rb") as handle:
            payload = handle.read()
        arrow_paths = []
        for _, arg, _ in pickletools.genops(payload):
            if isinstance(arg, str) and arg.endswith(".arrow"):
                arrow_paths.append(arg)
        if arrow_paths:
            return f"The original Arrow cache path recorded in the pickle is: {arrow_paths[0]}"
    except Exception:
        pass
    return ""


def build_planner(strategy: str, model_name: str):
    if strategy == "direct":
        return Planner(model_name=model_name, agent_prompt=planner_agent_prompt)
    if strategy == "cot":
        return Planner(model_name=model_name, agent_prompt=cot_planner_agent_prompt)
    if strategy == "react":
        return ReactPlanner(model_name=model_name, agent_prompt=react_planner_agent_prompt)
    if strategy == "reflexion":
        return ReactReflectPlanner(
            model_name=model_name,
            agent_prompt=react_reflect_planner_agent_prompt,
            reflect_prompt=reflect_prompt,
        )
    if strategy == "hypertree":
        return HTPlanner(model_name=model_name)
    raise ValueError(f"Unknown strategy {strategy!r}")


def output_file(output_dir: str, set_type: str, strategy: str, model_name: str) -> Path:
    base = Path(output_dir) if output_dir else TRAVELPLANNER_ROOT / "outputs"
    if base.suffix == ".jsonl":
        base.parent.mkdir(parents=True, exist_ok=True)
        return base
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{strategy}_{model_name}_{set_type}.jsonl"


def iter_selected(data: List[dict], start: int, limit: int) -> Iterable[tuple[int, dict]]:
    start = max(start, 1)
    end = len(data) if limit <= 0 else min(len(data), start + limit - 1)
    for number in range(start, end + 1):
        yield number, data[number - 1]


def run_one(planner, strategy: str, model_name: str, query_data: dict, number: int) -> dict:
    reference_information = query_data.get("reference_information", "")
    if strategy == "hypertree":
        return planner.run(reference_information, query_data, number)
    if strategy == "direct":
        result = planner.run(text=reference_information, query=query_data["query"], number=number)
        return {"idx": number, "query": query_data["query"], f"{model_name}_{strategy}_sole-planning_results": result}
    if strategy in {"react", "reflexion"}:
        result, scratchpad = planner.run(query_data["query"], given_information=reference_information)
        return {
            "idx": number,
            "query": query_data["query"],
            f"{model_name}_{strategy}_sole-planning_results": result,
            f"{model_name}_{strategy}_sole-planning_results_logs": scratchpad,
        }
    result = planner.run(query_data["query"], given_information=reference_information)
    return {"idx": number, "query": query_data["query"], f"{model_name}_{strategy}_sole-planning_results": result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_type", type=str, default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--model_name", type=str, default="offline-htp")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--strategy", type=str, default="hypertree", choices=["direct", "cot", "react", "reflexion", "hypertree"])
    parser.add_argument("--reflection", type=bool, default=False)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data = load_dataset_split(args.set_type)
    planner = build_planner(args.strategy, args.model_name)
    target = output_file(args.output_dir, args.set_type, args.strategy, args.model_name)

    with open(target, "w", encoding="utf-8") as handle:
        for number, query_data in tqdm(list(iter_selected(data, args.start, args.limit))):
            try:
                result = run_one(planner, args.strategy, args.model_name, query_data, number)
            except Exception as exc:
                result = {"idx": number, "query": query_data.get("query"), "plan": [], "error": str(exc)}
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            time.sleep(0.01)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
