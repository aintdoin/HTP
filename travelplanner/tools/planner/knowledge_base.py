from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from paths import data_path
from utils.func import extract_before_parenthesis


ROOM_TYPE_MAP = {
    "shared room": "Shared room",
    "private room": "Private room",
    "entire room": "Entire home/apt",
}


@dataclass(frozen=True)
class TransportationOption:
    mode: str
    origin: str
    destination: str
    date: str
    description: str
    unit_cost: int
    total_cost: int
    available: bool
    non_conflicting: bool
    preference_ok: bool
    rank_key: tuple


@dataclass(frozen=True)
class AccommodationChoice:
    name: str
    city: str
    description: str
    nightly_unit_cost: float
    total_cost: int
    capacity: int
    minimum_nights: int
    room_type: str
    house_rules: str
    feasible: bool
    reasons: Sequence[str]


@dataclass(frozen=True)
class RestaurantChoice:
    name: str
    city: str
    description: str
    average_cost: int
    total_cost: int
    cuisines: str
    rating: float
    cuisine_hits: Sequence[str]


@dataclass(frozen=True)
class AttractionChoice:
    name: str
    city: str
    description: str


class TravelKnowledgeBase:
    """Offline tool chain over TravelPlanner's external knowledge base."""

    def __init__(self) -> None:
        self.flights = pd.read_csv(data_path("flights", "clean_Flights_2022.csv")).dropna()[
            [
                "Flight Number",
                "Price",
                "DepTime",
                "ArrTime",
                "ActualElapsedTime",
                "FlightDate",
                "OriginCityName",
                "DestCityName",
                "Distance",
            ]
        ]
        self.accommodations = pd.read_csv(data_path("accommodations", "clean_accommodations_2022.csv")).dropna()[
            [
                "NAME",
                "price",
                "room type",
                "house_rules",
                "minimum nights",
                "maximum occupancy",
                "review rate number",
                "city",
            ]
        ]
        self.restaurants = pd.read_csv(data_path("restaurants", "clean_restaurant_2022.csv")).dropna()[
            ["Name", "Average Cost", "Cuisines", "Aggregate Rating", "City"]
        ]
        self.attractions = pd.read_csv(data_path("attractions", "attractions.csv")).dropna()[
            ["Name", "Latitude", "Longitude", "Address", "Phone", "Website", "City"]
        ]
        self.distance = pd.read_csv(data_path("googleDistanceMatrix", "distance.csv"))
        self.city_state = self._load_city_state()
        self.state_cities = self._load_state_cities()

    def cities_in_state(self, state: str) -> List[str]:
        return list(self.state_cities.get(state, []))

    def known_city(self, city: str) -> bool:
        return extract_before_parenthesis(city) in self.city_state

    def cities_available_in_reference(self, reference_information: object) -> List[str]:
        text = str(reference_information or "")
        cities = []
        for pattern in (r"Attractions in ([^'\",:]+)", r"Restaurants in ([^'\",:]+)", r"Accommodations in ([^'\",:]+)"):
            for city in re.findall(pattern, text):
                city = city.strip()
                if city and city not in cities and self.known_city(city):
                    cities.append(city)
        return cities

    def transportation_options(
        self,
        origin: str,
        destination: str,
        date: str,
        people_number: int,
        local_constraint: Dict[str, object],
        self_driving_locked: bool = False,
    ) -> List[TransportationOption]:
        origin = extract_before_parenthesis(origin)
        destination = extract_before_parenthesis(destination)
        options = [
            self._flight_option(origin, destination, date, people_number, local_constraint, self_driving_locked),
            self._distance_option("Self-driving", origin, destination, date, people_number, local_constraint, self_driving_locked),
            self._distance_option("Taxi", origin, destination, date, people_number, local_constraint, self_driving_locked),
        ]
        return [option for option in options if option.available and option.preference_ok and option.non_conflicting]

    def accommodation_choices(
        self,
        city: str,
        nights: int,
        people_number: int,
        local_constraint: Dict[str, object],
        budget_room: Optional[int] = None,
        limit: int = 20,
    ) -> List[AccommodationChoice]:
        city = extract_before_parenthesis(city)
        data = self.accommodations[self.accommodations["city"] == city].copy()
        if data.empty:
            return []

        choices: List[AccommodationChoice] = []
        for _, row in data.iterrows():
            reasons = []
            min_nights = int(math.ceil(float(row["minimum nights"])))
            capacity = max(1, int(row["maximum occupancy"]))
            rooms = math.ceil(people_number / capacity)
            total_cost = int(float(row["price"]) * rooms * max(nights, 1))
            if nights < min_nights:
                reasons.append(f"minimum nights {min_nights} exceeds planned stay {nights}")
            if not self._room_type_ok(row["room type"], local_constraint.get("room type")):
                reasons.append(f"room type {row['room type']} violates {local_constraint.get('room type')}")
            if not self._house_rule_ok(row["house_rules"], local_constraint.get("house rule")):
                reasons.append(f"house rule {row['house_rules']} violates {local_constraint.get('house rule')}")
            if budget_room is not None and total_cost > budget_room:
                reasons.append(f"cost {total_cost} exceeds soft room budget {budget_room}")
            description = f"{row['NAME']}, {city}"
            choices.append(
                AccommodationChoice(
                    name=str(row["NAME"]),
                    city=city,
                    description=description,
                    nightly_unit_cost=float(row["price"]),
                    total_cost=total_cost,
                    capacity=capacity,
                    minimum_nights=min_nights,
                    room_type=str(row["room type"]),
                    house_rules=str(row["house_rules"]),
                    feasible=not reasons,
                    reasons=reasons,
                )
            )
        return sorted(
            choices,
            key=lambda item: (
                not item.feasible,
                item.total_cost,
                -item.capacity,
                item.minimum_nights,
                item.name,
            ),
        )[:limit]

    def restaurant_choices(
        self,
        city: str,
        people_number: int,
        required_cuisines: Optional[Sequence[str]],
        used_restaurants: Iterable[str],
        limit: int = 80,
    ) -> List[RestaurantChoice]:
        city = extract_before_parenthesis(city)
        used = set(used_restaurants)
        data = self.restaurants[self.restaurants["City"] == city].copy()
        if data.empty:
            return []
        required = list(required_cuisines or [])
        choices = []
        for _, row in data.iterrows():
            description = f"{row['Name']}, {city}"
            if description in used:
                continue
            cuisines = str(row["Cuisines"])
            hits = [cuisine for cuisine in required if cuisine in cuisines]
            average_cost = int(row["Average Cost"])
            choices.append(
                RestaurantChoice(
                    name=str(row["Name"]),
                    city=city,
                    description=description,
                    average_cost=average_cost,
                    total_cost=average_cost * people_number,
                    cuisines=cuisines,
                    rating=float(row["Aggregate Rating"]),
                    cuisine_hits=hits,
                )
            )
        return sorted(
            choices,
            key=lambda item: (
                -len(item.cuisine_hits),
                item.total_cost,
                -item.rating,
                item.name,
            ),
        )[:limit]

    def attraction_choices(self, city: str, used_attractions: Iterable[str], limit: int = 40) -> List[AttractionChoice]:
        city = extract_before_parenthesis(city)
        used = set(used_attractions)
        data = self.attractions[self.attractions["City"] == city].copy()
        if data.empty:
            return []
        choices = []
        for _, row in data.iterrows():
            description = f"{row['Name']}, {city}"
            if description in used:
                continue
            choices.append(AttractionChoice(name=str(row["Name"]), city=city, description=description))
        return choices[:limit]

    def _flight_option(
        self,
        origin: str,
        destination: str,
        date: str,
        people_number: int,
        local_constraint: Dict[str, object],
        self_driving_locked: bool,
    ) -> TransportationOption:
        data = self.flights[
            (self.flights["OriginCityName"] == origin)
            & (self.flights["DestCityName"] == destination)
            & (self.flights["FlightDate"] == date)
        ]
        preference_ok = local_constraint.get("transportation") != "no flight"
        non_conflicting = not self_driving_locked
        if data.empty:
            return TransportationOption(
                "Flight",
                origin,
                destination,
                date,
                "",
                0,
                0,
                False,
                non_conflicting,
                preference_ok,
                (9, 0),
            )
        row = data.sort_values(["Price", "DepTime", "Flight Number"]).iloc[0]
        unit_cost = int(row["Price"])
        description = (
            f"Flight Number: {row['Flight Number']}, from {origin} to {destination}, "
            f"Departure Time: {row['DepTime']}, Arrival Time: {row['ArrTime']}"
        )
        return TransportationOption(
            "Flight",
            origin,
            destination,
            date,
            description,
            unit_cost,
            unit_cost * people_number,
            True,
            non_conflicting,
            preference_ok,
            (unit_cost * people_number, 0),
        )

    def _distance_option(
        self,
        mode: str,
        origin: str,
        destination: str,
        date: str,
        people_number: int,
        local_constraint: Dict[str, object],
        self_driving_locked: bool,
    ) -> TransportationOption:
        response = self.distance[(self.distance["origin"] == origin) & (self.distance["destination"] == destination)]
        preference_ok = not (mode == "Self-driving" and local_constraint.get("transportation") == "no self-driving")
        if response.empty:
            return TransportationOption(mode, origin, destination, date, "", 0, 0, False, True, preference_ok, (9, 0))
        row = response.iloc[0]
        duration = str(row["duration"])
        distance = str(row["distance"])
        if not duration or duration == "nan" or "day" in duration.lower() or not distance or distance == "nan":
            return TransportationOption(mode, origin, destination, date, "", 0, 0, False, True, preference_ok, (9, 0))
        km = int(float(distance.replace("km", "").replace(",", "").strip()))
        if mode == "Self-driving":
            unit_cost = int(km * 0.05)
            multiplier = math.ceil(people_number / 5)
            non_conflicting = True
        else:
            unit_cost = km
            multiplier = math.ceil(people_number / 4)
            non_conflicting = not self_driving_locked
        total_cost = unit_cost * multiplier
        description = f"{mode}, from {origin} to {destination}, duration: {duration}, distance: {distance}, cost: {unit_cost}"
        return TransportationOption(
            mode,
            origin,
            destination,
            date,
            description,
            unit_cost,
            total_cost,
            True,
            non_conflicting,
            preference_ok,
            (total_cost, 1 if mode == "Self-driving" else 2),
        )

    def _load_city_state(self) -> Dict[str, str]:
        result = {}
        with open(data_path("background", "citySet_with_states.txt"), encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                city, state = line.split("\t")
                result[city] = state
        return result

    def _load_state_cities(self) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for city, state in self.city_state.items():
            result.setdefault(state, []).append(city)
        return result

    @staticmethod
    def _room_type_ok(actual: str, requested: object) -> bool:
        if requested is None:
            return True
        requested = str(requested)
        if requested == "not shared room":
            return actual != "Shared room"
        expected = ROOM_TYPE_MAP.get(requested)
        return expected is None or actual == expected

    @staticmethod
    def _house_rule_ok(house_rules: str, requested: object) -> bool:
        if requested is None:
            return True
        blocked = {
            "smoking": "No smoking",
            "parties": "No parties",
            "children under 10": "No children under 10",
            "visitors": "No visitors",
            "pets": "No pets",
        }.get(str(requested))
        return blocked is None or blocked not in str(house_rules)
