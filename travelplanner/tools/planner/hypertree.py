from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence


@dataclass(frozen=True)
class QuerySpec:
    org: str
    dest: str
    days: int
    visiting_city_number: int
    dates: List[str]
    people_number: int
    local_constraint: Dict[str, object]
    budget: int
    query: str
    level: str = ""


@dataclass(frozen=True)
class HyperRule:
    start: str
    children: Sequence[str]
    description: str


@dataclass
class HyperTreeNode:
    label: str
    rule_name: Optional[str] = None
    branch_probability: float = 1.0
    children: List["HyperTreeNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return not self.children

    def labels(self) -> List[str]:
        result = [self.label]
        for child in self.children:
            result.extend(child.labels())
        return result

    def leaves(self) -> List["HyperTreeNode"]:
        if self.is_leaf():
            return [self]
        result: List[HyperTreeNode] = []
        for child in self.children:
            result.extend(child.leaves())
        return result

    def show(self, depth: int = 0) -> str:
        prefix = "    " * depth
        lines = [f"{prefix}{self.label}"]
        for child in self.children:
            lines.append(child.show(depth + 1))
        return "\n".join(lines)


@dataclass
class HyperChain:
    labels: List[str]
    probability: float = 1.0
    score: float = 0.0

    def text(self) -> str:
        return " -> ".join(self.labels)


@dataclass
class ConstructionEvent:
    phase: str
    selected_node: str
    rule: str
    children: List[str]
    rationale: str


class TravelHyperTreeLibrary:
    """TravelPlanner HyperTree library from Appendix E.1 of HTP."""

    BASE_RULES: Dict[str, HyperRule] = {
        "[Plan]": HyperRule(
            "[Plan]",
            ("[Transportation]", "[Accommodation]", "[Attraction]", "[Dining]"),
            "Divide the plan into transportation, accommodation, attractions, and dining.",
        ),
        "[Transportation from A to B]": HyperRule(
            "[Transportation from A to B]",
            ("[Self-driving]", "[Taxi]", "[Flight]"),
            "Choose among self-driving, taxi, and flight for each travel segment.",
        ),
        "[Self-driving]": HyperRule(
            "[Self-driving]",
            (
                "[transportation availability]",
                "[transportation preference]",
                "[transportation cost]",
                "[non-conflicting]",
            ),
            "Evaluate self-driving availability, user preference, cost, and mode consistency.",
        ),
        "[Taxi]": HyperRule(
            "[Taxi]",
            (
                "[transportation availability]",
                "[transportation preference]",
                "[transportation cost]",
                "[non-conflicting]",
            ),
            "Evaluate taxi availability, user preference, cost, and mode consistency.",
        ),
        "[Flight]": HyperRule(
            "[Flight]",
            (
                "[transportation availability]",
                "[transportation preference]",
                "[transportation cost]",
                "[non-conflicting]",
            ),
            "Evaluate flight availability, user preference, cost, and mode consistency.",
        ),
        "[Accommodation for A]": HyperRule(
            "[Accommodation for A]",
            ("[minimum stay]", "[house rule]", "[room type]", "[accommodation cost]"),
            "Evaluate stay length, house rules, room type, and accommodation cost.",
        ),
        "[Dining for A]": HyperRule(
            "[Dining for A]",
            ("[cuisine]", "[dining cost]"),
            "Evaluate restaurant cuisine coverage and dining cost.",
        ),
    }

    def __init__(self, spec: QuerySpec, city_resolver: Callable[[QuerySpec], Sequence[str]]) -> None:
        self.spec = spec
        self.city_resolver = city_resolver

    def rules_as_text(self) -> str:
        lines = []
        for rule in self.BASE_RULES.values():
            lines.append(f"{rule.start} -> {''.join(rule.children)} # {rule.description}")
        lines.extend(
            [
                "[Transportation] -> {{specific transportation segments}}",
                "[Accommodation] -> {{specific accommodation for each city}}",
                "[Attraction] -> {{specific attraction for each city}}",
                "[Dining] -> {{specific dining for each city}}",
            ]
        )
        return "\n".join(lines)

    def is_divisible(self, label: str) -> bool:
        if label in self.BASE_RULES:
            return True
        return label in {"[Transportation]", "[Accommodation]", "[Attraction]", "[Dining]"}

    def expand(self, label: str) -> List[str]:
        if label == "[Transportation]":
            cities = self.route_cities()
            return [f"[Transportation from {cities[i]} to {cities[i + 1]}]" for i in range(len(cities) - 1)]
        if label == "[Accommodation]":
            return [f"[Accommodation for {city}]" for city in self.visit_cities()]
        if label == "[Attraction]":
            return [f"[Attraction for {city}]" for city in self.visit_cities()]
        if label == "[Dining]":
            return [f"[Dining for {city}]" for city in self.visit_cities()]
        if label.startswith("[Transportation from ") and label.endswith("]"):
            return list(self.BASE_RULES["[Transportation from A to B]"].children)
        if label.startswith("[Accommodation for ") and label.endswith("]"):
            return list(self.BASE_RULES["[Accommodation for A]"].children)
        if label.startswith("[Dining for ") and label.endswith("]"):
            return list(self.BASE_RULES["[Dining for A]"].children)
        if label in self.BASE_RULES:
            return list(self.BASE_RULES[label].children)
        return []

    def rule_name(self, label: str) -> str:
        if label in self.BASE_RULES:
            return label
        if label.startswith("[Transportation from "):
            return "[Transportation from A to B]"
        if label.startswith("[Accommodation for "):
            return "[Accommodation for A]"
        if label.startswith("[Dining for "):
            return "[Dining for A]"
        if label in {"[Transportation]", "[Accommodation]", "[Attraction]", "[Dining]"}:
            return label
        return ""

    def visit_cities(self) -> List[str]:
        return list(self.city_resolver(self.spec))

    def route_cities(self) -> List[str]:
        return [self.spec.org, *self.visit_cities(), self.spec.org]


class TopDownHyperTreeConstructor:
    """Deterministic HTP constructor with the same phases as Algorithm 1."""

    def __init__(self, library: TravelHyperTreeLibrary, max_depth: int = 12, width: int = 4) -> None:
        self.library = library
        self.max_depth = max_depth
        self.width = width
        self.events: List[ConstructionEvent] = []

    def build(self) -> HyperTreeNode:
        root = HyperTreeNode("[Plan]")
        for _ in range(self.max_depth):
            candidates = [leaf for leaf in root.leaves() if self.library.is_divisible(leaf.label)]
            if not candidates:
                break
            for node in self._select_nodes(candidates):
                children = self.library.expand(node.label)
                if not children:
                    continue
                node.rule_name = self.library.rule_name(node.label)
                node.children = [HyperTreeNode(child) for child in children if child != node.label]
                self.events.append(
                    ConstructionEvent(
                        phase="selection-expansion-construction",
                        selected_node=node.label,
                        rule=node.rule_name or "",
                        children=[child.label for child in node.children],
                        rationale="Selected the highest-priority divisible leaf in the active hyperchain and attached all parallel subtasks required by the rule.",
                    )
                )
            if not any(self.library.is_divisible(leaf.label) for leaf in root.leaves()):
                break
        self.events.append(
            ConstructionEvent(
                phase="decision",
                selected_node="[Plan]",
                rule="optimal-hyperchain",
                children=[leaf.label for leaf in root.leaves()],
                rationale="The constructed outline keeps every TravelPlanner aspect and all route-specific subtasks; no branch is pruned because the generated width stays within the configured limit.",
            )
        )
        return root

    def _select_nodes(self, candidates: Sequence[HyperTreeNode]) -> List[HyperTreeNode]:
        priority = {
            "[Plan]": 0,
            "[Transportation]": 1,
            "[Accommodation]": 2,
            "[Dining]": 3,
            "[Attraction]": 4,
            "[Flight]": 5,
            "[Self-driving]": 6,
            "[Taxi]": 7,
        }

        def rank(node: HyperTreeNode) -> tuple:
            label = node.label
            if label.startswith("[Transportation from "):
                return (1, label)
            if label.startswith("[Accommodation for "):
                return (2, label)
            if label.startswith("[Dining for "):
                return (3, label)
            return (priority.get(label, 99), label)

        return sorted(candidates, key=rank)[: self.width]


def flatten_events(events: Iterable[ConstructionEvent]) -> List[dict]:
    return [
        {
            "phase": event.phase,
            "selected_node": event.selected_node,
            "rule": event.rule,
            "children": event.children,
            "rationale": event.rationale,
        }
        for event in events
    ]
