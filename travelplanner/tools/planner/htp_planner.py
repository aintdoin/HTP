from __future__ import annotations

import ast
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tools.planner.hypertree import (
    QuerySpec,
    TopDownHyperTreeConstructor,
    TravelHyperTreeLibrary,
    flatten_events,
)
from tools.planner.knowledge_base import (
    AccommodationChoice,
    RestaurantChoice,
    TransportationOption,
    TravelKnowledgeBase,
)
from utils.func import extract_before_parenthesis


@dataclass
class TaskRecord:
    node: str
    status: str
    evidence: Dict[str, object] = field(default_factory=dict)
    decision: Optional[str] = None
    cost: int = 0
    diagnostics: List[str] = field(default_factory=list)


@dataclass
class PlanningState:
    spec: QuerySpec
    route: List[str]
    day_city: List[str]
    city_nights: Dict[str, int]
    total_cost: int = 0
    used_transportation_modes: List[str] = field(default_factory=list)
    used_restaurants: List[str] = field(default_factory=list)
    used_attractions: List[str] = field(default_factory=list)
    task_records: List[TaskRecord] = field(default_factory=list)
    cuisine_coverage: Dict[str, bool] = field(default_factory=dict)
    budget_remaining: int = 0

    def add_record(self, record: TaskRecord) -> None:
        self.task_records.append(record)
        self.total_cost += int(record.cost or 0)
        self.budget_remaining = self.spec.budget - self.total_cost

    def trace(self) -> List[dict]:
        return [
            {
                "node": record.node,
                "status": record.status,
                "decision": record.decision,
                "cost": record.cost,
                "evidence": record.evidence,
                "diagnostics": record.diagnostics,
            }
            for record in self.task_records
        ]


class SelfGuidedTravelPlanningHub:
    """Executes HTP leaf subtasks against the offline knowledge base."""

    def __init__(self, kb: TravelKnowledgeBase) -> None:
        self.kb = kb

    def solve(self, spec: QuerySpec, reference_information: object = None) -> Tuple[List[dict], PlanningState, str]:
        route = self._resolve_route(spec, reference_information)
        day_city = self._assign_day_city(spec, route)
        city_nights = self._city_nights(day_city)
        state = PlanningState(
            spec=spec,
            route=route,
            day_city=day_city,
            city_nights=city_nights,
            budget_remaining=spec.budget,
            cuisine_coverage={cuisine: False for cuisine in spec.local_constraint.get("cuisine") or []},
        )
        plan = self._empty_plan(spec, day_city)
        self._plan_transportation(plan, state)
        self._plan_accommodations(plan, state)
        self._plan_attractions(plan, state)
        self._plan_dining(plan, state)
        self._repair_budget(plan, state)
        thought = self._build_reasoning_trace(state)
        return plan, state, thought

    def _resolve_route(self, spec: QuerySpec, reference_information: object) -> List[str]:
        if spec.visiting_city_number == 1:
            return [spec.org, extract_before_parenthesis(spec.dest), spec.org]
        ref_cities = self.kb.cities_available_in_reference(reference_information)
        state_cities = set(self.kb.cities_in_state(spec.dest))
        candidates = [city for city in ref_cities if city in state_cities and city != spec.org]
        if len(candidates) < spec.visiting_city_number:
            candidates.extend([city for city in self.kb.cities_in_state(spec.dest) if city not in candidates and city != spec.org])
        visit = candidates[: spec.visiting_city_number]
        if len(visit) < spec.visiting_city_number:
            visit.extend([spec.dest] * (spec.visiting_city_number - len(visit)))
        return [spec.org, *visit, spec.org]

    def _assign_day_city(self, spec: QuerySpec, route: Sequence[str]) -> List[str]:
        visits = list(route[1:-1])
        if not visits:
            visits = [spec.dest]
        base = spec.days // len(visits)
        remainder = spec.days % len(visits)
        day_city = []
        for idx, city in enumerate(visits):
            span = base + (1 if idx < remainder else 0)
            day_city.extend([city] * span)
        return day_city[: spec.days]

    @staticmethod
    def _city_nights(day_city: Sequence[str]) -> Dict[str, int]:
        nights: Dict[str, int] = {}
        for city in day_city[:-1]:
            nights[city] = nights.get(city, 0) + 1
        return nights

    @staticmethod
    def _empty_plan(spec: QuerySpec, day_city: Sequence[str]) -> List[dict]:
        plan = []
        for idx, city in enumerate(day_city, start=1):
            plan.append(
                {
                    "days": idx,
                    "current_city": city,
                    "transportation": "-",
                    "breakfast": "-",
                    "attraction": "-",
                    "lunch": "-",
                    "dinner": "-",
                    "accommodation": "-",
                }
            )
        return plan

    def _plan_transportation(self, plan: List[dict], state: PlanningState) -> None:
        legs = self._transport_legs(state)
        self_driving_locked = False
        for day_idx, origin, destination, date in legs:
            options = self.kb.transportation_options(
                origin,
                destination,
                date,
                state.spec.people_number,
                state.spec.local_constraint,
                self_driving_locked=self_driving_locked,
            )
            if not options:
                state.add_record(
                    TaskRecord(
                        node=f"[Transportation from {origin} to {destination}]",
                        status="failed",
                        diagnostics=["No feasible transportation option returned by the knowledge base."],
                    )
                )
                continue
            chosen = sorted(options, key=lambda item: item.rank_key)[0]
            plan[day_idx]["current_city"] = f"from {origin} to {destination}"
            plan[day_idx]["transportation"] = chosen.description
            state.used_transportation_modes.append(chosen.mode)
            if chosen.mode == "Self-driving":
                self_driving_locked = True
            state.add_record(
                TaskRecord(
                    node=f"[Transportation from {origin} to {destination}]",
                    status="completed",
                    evidence={
                        "date": date,
                        "candidates": [
                            {
                                "mode": option.mode,
                                "available": option.available,
                                "preference_ok": option.preference_ok,
                                "non_conflicting": option.non_conflicting,
                                "total_cost": option.total_cost,
                                "description": option.description,
                            }
                            for option in options
                        ],
                    },
                    decision=chosen.description,
                    cost=chosen.total_cost,
                )
            )

    def _transport_legs(self, state: PlanningState) -> List[Tuple[int, str, str, str]]:
        day_city = state.day_city
        legs: List[Tuple[int, str, str, str]] = []
        if not day_city:
            return legs
        legs.append((0, state.spec.org, day_city[0], state.spec.dates[0]))
        for idx in range(1, len(day_city)):
            if day_city[idx] != day_city[idx - 1]:
                legs.append((idx, day_city[idx - 1], day_city[idx], state.spec.dates[idx]))
        legs.append((state.spec.days - 1, day_city[-1], state.spec.org, state.spec.dates[-1]))
        return legs

    def _plan_accommodations(self, plan: List[dict], state: PlanningState) -> None:
        for city, nights in state.city_nights.items():
            soft_budget = max(0, state.budget_remaining)
            choices = self.kb.accommodation_choices(
                city,
                nights=nights,
                people_number=state.spec.people_number,
                local_constraint=state.spec.local_constraint,
                budget_room=soft_budget if soft_budget else None,
            )
            feasible = [choice for choice in choices if choice.feasible]
            chosen = feasible[0] if feasible else (choices[0] if choices else None)
            if chosen is None:
                state.add_record(
                    TaskRecord(
                        node=f"[Accommodation for {city}]",
                        status="failed",
                        diagnostics=["No accommodation options found."],
                    )
                )
                continue
            for idx, unit in enumerate(plan[:-1]):
                if extract_before_parenthesis(unit["current_city"].split(" to ")[-1]) == city or extract_before_parenthesis(unit["current_city"]) == city:
                    unit["accommodation"] = chosen.description
            state.add_record(
                TaskRecord(
                    node=f"[Accommodation for {city}]",
                    status="completed" if chosen.feasible else "degraded",
                    evidence={
                        "nights": nights,
                        "top_candidates": [
                            {
                                "name": choice.description,
                                "total_cost": choice.total_cost,
                                "minimum_nights": choice.minimum_nights,
                                "room_type": choice.room_type,
                                "house_rules": choice.house_rules,
                                "feasible": choice.feasible,
                                "reasons": list(choice.reasons),
                            }
                            for choice in choices[:8]
                        ],
                    },
                    decision=chosen.description,
                    cost=chosen.total_cost,
                    diagnostics=list(chosen.reasons),
                )
            )

    def _plan_attractions(self, plan: List[dict], state: PlanningState) -> None:
        for idx, unit in enumerate(plan):
            city = self._city_for_day(unit)
            if idx == state.spec.days - 1 and "from " in unit["current_city"].lower():
                state.add_record(TaskRecord(node=f"[Attraction for {city} day {idx + 1}]", status="skipped", decision="-"))
                continue
            choices = self.kb.attraction_choices(city, state.used_attractions)
            count = 2 if "from " not in unit["current_city"].lower() else 1
            selected = choices[:count]
            if selected:
                for choice in selected:
                    state.used_attractions.append(choice.description)
                unit["attraction"] = "".join(f"{choice.description};" for choice in selected)
                state.add_record(
                    TaskRecord(
                        node=f"[Attraction for {city} day {idx + 1}]",
                        status="completed",
                        evidence={"selected_count": len(selected), "available_count": len(choices)},
                        decision=unit["attraction"],
                    )
                )
            else:
                state.add_record(
                    TaskRecord(
                        node=f"[Attraction for {city} day {idx + 1}]",
                        status="failed",
                        diagnostics=["No unused attractions found."],
                    )
                )

    def _plan_dining(self, plan: List[dict], state: PlanningState) -> None:
        meal_slots = self._meal_slots(plan)
        required_cuisines = list(state.spec.local_constraint.get("cuisine") or [])

        for cuisine in required_cuisines:
            slot_idx = self._find_slot_for_cuisine(plan, meal_slots, state, cuisine)
            if slot_idx is not None:
                meal_slots.pop(slot_idx)

        for slot in meal_slots:
            day_idx, meal, city = slot
            choice = self._choose_restaurant(city, state, required_cuisines)
            if choice is None:
                state.add_record(TaskRecord(node=f"[Dining for {city} {meal} day {day_idx + 1}]", status="failed"))
                continue
            self._assign_restaurant(plan, state, day_idx, meal, city, choice)

    def _find_slot_for_cuisine(
        self,
        plan: List[dict],
        meal_slots: Sequence[Tuple[int, str, str]],
        state: PlanningState,
        cuisine: str,
    ) -> Optional[int]:
        for slot_idx, (day_idx, meal, city) in enumerate(meal_slots):
            choices = self.kb.restaurant_choices(city, state.spec.people_number, [cuisine], state.used_restaurants)
            matches = [choice for choice in choices if cuisine in choice.cuisine_hits]
            if matches:
                self._assign_restaurant(plan, state, day_idx, meal, city, matches[0], cuisine)
                state.cuisine_coverage[cuisine] = True
                return slot_idx
        return None

    def _choose_restaurant(
        self,
        city: str,
        state: PlanningState,
        required_cuisines: Sequence[str],
    ) -> Optional[RestaurantChoice]:
        choices = self.kb.restaurant_choices(city, state.spec.people_number, required_cuisines, state.used_restaurants)
        return choices[0] if choices else None

    def _assign_restaurant(
        self,
        plan: List[dict],
        state: PlanningState,
        day_idx: int,
        meal: str,
        city: str,
        choice: RestaurantChoice,
        required_cuisine: Optional[str] = None,
    ) -> None:
        plan[day_idx][meal] = choice.description
        state.used_restaurants.append(choice.description)
        for cuisine in choice.cuisine_hits:
            state.cuisine_coverage[cuisine] = True
        state.add_record(
            TaskRecord(
                node=f"[Dining for {city} {meal} day {day_idx + 1}]",
                status="completed",
                evidence={
                    "average_cost": choice.average_cost,
                    "cuisines": choice.cuisines,
                    "rating": choice.rating,
                    "required_cuisine": required_cuisine,
                },
                decision=choice.description,
                cost=choice.total_cost,
            )
        )

    def _meal_slots(self, plan: Sequence[dict]) -> List[Tuple[int, str, str]]:
        slots = []
        for idx, unit in enumerate(plan):
            city = self._city_for_day(unit)
            in_transit = "from " in unit["current_city"].lower()
            if not in_transit:
                slots.extend([(idx, "breakfast", city), (idx, "lunch", city), (idx, "dinner", city)])
            else:
                if idx == 0:
                    slots.append((idx, "dinner", city))
                elif idx == len(plan) - 1:
                    slots.append((idx, "breakfast", city))
                else:
                    slots.append((idx, "dinner", city))
        return slots

    @staticmethod
    def _city_for_day(unit: dict) -> str:
        current_city = unit["current_city"]
        if " to " in current_city:
            return extract_before_parenthesis(current_city.split(" to ")[-1])
        return extract_before_parenthesis(current_city)

    def _repair_budget(self, plan: List[dict], state: PlanningState) -> None:
        if state.total_cost <= state.spec.budget:
            state.add_record(
                TaskRecord(
                    node="[cost]",
                    status="completed",
                    evidence={"total_cost": state.total_cost, "budget": state.spec.budget},
                    decision="Plan is within budget.",
                )
            )
            return
        state.add_record(
            TaskRecord(
                node="[cost]",
                status="degraded",
                evidence={"total_cost": state.total_cost, "budget": state.spec.budget},
                decision="Budget exceeded after cheapest feasible local decisions.",
                diagnostics=["No further deterministic repair available without violating required fields."],
            )
        )

    def _build_reasoning_trace(self, state: PlanningState) -> str:
        lines = [
            f"First, extract query facts: days={state.spec.days}, visiting_city_number={state.spec.visiting_city_number}, people_number={state.spec.people_number}, budget={state.spec.budget}.",
            "Break down the travel planning into four parallel subtasks: transportation, accommodation, attractions, and dining.",
            f"Route selected by self-guided planning: {' -> '.join(state.route)}.",
        ]
        for record in state.task_records:
            lines.append(f"<Tab>{record.node}: {record.status}.")
            if record.decision:
                lines.append(f"<Tab><Tab>Decision: {record.decision}.")
            if record.cost:
                lines.append(f"<Tab><Tab>Cost contribution: ${record.cost}.")
            if record.diagnostics:
                lines.append(f"<Tab><Tab>Diagnostics: {'; '.join(record.diagnostics)}.")
            lines.append("<EOS>")
        lines.append(f"Total estimated cost: ${state.total_cost}; remaining budget: ${state.budget_remaining}.")
        return "\n".join(lines)


class HTPlanner:
    """End-to-end TravelPlanner implementation of HyperTree Planning."""

    def __init__(self, model_name: str = "offline-htp", max_depth: int = 12, width: int = 4, **_: object) -> None:
        self.model_name = model_name
        self.kb = TravelKnowledgeBase()
        self.hub = SelfGuidedTravelPlanningHub(self.kb)
        self.max_depth = max_depth
        self.width = width

    def run(self, given_information: object, query_data: Dict[str, object], number: int) -> dict:
        spec = normalize_query(query_data)
        library = TravelHyperTreeLibrary(spec, city_resolver=lambda _: self.hub._resolve_route(spec, given_information)[1:-1])
        constructor = TopDownHyperTreeConstructor(library, max_depth=self.max_depth, width=self.width)
        hypertree = constructor.build()
        plan, state, thought = self.hub.solve(spec, given_information)
        result = {
            "idx": number,
            "query": spec.query,
            "plan": plan,
            "hypertree_outline": hypertree.show(),
            "hypertree_events": flatten_events(constructor.events),
            "thought": thought,
            "state_trace": state.trace(),
            "total_cost": state.total_cost,
            "budget": spec.budget,
            "model_name": self.model_name,
        }
        result["validation_preview"] = self._validate(spec, plan)
        return result

    @staticmethod
    def _validate(spec: QuerySpec, plan: List[dict]) -> dict:
        query = {
            "org": spec.org,
            "dest": spec.dest,
            "days": spec.days,
            "visiting_city_number": spec.visiting_city_number,
            "date": spec.dates,
            "people_number": spec.people_number,
            "local_constraint": spec.local_constraint,
            "budget": spec.budget,
            "query": spec.query,
            "level": spec.level or "easy",
        }
        cwd = os.getcwd()
        try:
            from evaluation.commonsense_constraint import evaluation as commonsense_eval
            from evaluation.hard_constraint import evaluation as hard_eval

            commonsense = commonsense_eval(query, plan)
            hard = hard_eval(query, plan) if commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0] else None
            return {"commonsense": _bool_map(commonsense), "hard": _bool_map(hard) if hard else None}
        except Exception as exc:
            return {"error": str(exc)}
        finally:
            os.chdir(cwd)


def normalize_query(query_data: Dict[str, object]) -> QuerySpec:
    local_constraint = _literal(query_data.get("local_constraint"), default={})
    local_constraint = _complete_constraints(dict(local_constraint or {}))
    dates = _literal(query_data.get("date"), default=query_data.get("date"))
    if isinstance(dates, str):
        dates = [dates]
    query = str(query_data["query"])
    days = int(query_data.get("days") or _infer_days(query, dates))
    dest = str(query_data["dest"])
    visiting_city_number = int(query_data.get("visiting_city_number") or (1 if days == 3 else max(1, (days - 1) // 2)))
    people_number = int(query_data.get("people_number") or _infer_people_number(query))
    budget = int(query_data.get("budget") or _infer_budget(query))
    return QuerySpec(
        org=str(query_data["org"]),
        dest=dest,
        days=days,
        visiting_city_number=visiting_city_number,
        dates=[str(date) for date in dates],
        people_number=people_number,
        local_constraint=dict(local_constraint or {}),
        budget=budget,
        query=query,
        level=str(query_data.get("level", "")),
    )


def _literal(value: object, default: object = None) -> object:
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except Exception:
            return default
    return value if value is not None else default


def _complete_constraints(local_constraint: Dict[str, object]) -> Dict[str, object]:
    defaults = {"house rule": None, "cuisine": None, "room type": None, "transportation": None}
    defaults.update(local_constraint)
    return defaults


def _infer_days(query: str, dates: Sequence[str]) -> int:
    match = re.search(r"(\d+)[-\s]*day", query, re.IGNORECASE)
    if match:
        return int(match.group(1))
    word_days = {"three": 3, "five": 5, "seven": 7}
    for word, value in word_days.items():
        if re.search(rf"\b{word}\b", query, re.IGNORECASE):
            return value
    return len(dates)


def _infer_people_number(query: str) -> int:
    lowered = query.lower()
    if "single person" in lowered or "one person" in lowered or "travel alone" in lowered or "designed for one individual" in lowered:
        return 1
    match = re.search(r"for\s+(\d+)\s+(?:people|persons|travelers|individuals)", lowered)
    if match:
        return int(match.group(1))
    word_numbers = {
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
    }
    for word, value in word_numbers.items():
        if re.search(rf"\b{word}\s+(?:people|persons|travelers|individuals)\b", lowered):
            return value
    return 1


def _infer_budget(query: str) -> int:
    matches = re.findall(r"\$?\s*([0-9][0-9,]*)", query)
    amounts = [int(match.replace(",", "")) for match in matches]
    plausible = [amount for amount in amounts if amount >= 100]
    return plausible[-1] if plausible else 10**9


def _bool_map(result: Optional[Dict[str, tuple]]) -> Optional[Dict[str, object]]:
    if result is None:
        return None
    return {key: value[0] for key, value in result.items()}


def result_to_jsonl(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)
