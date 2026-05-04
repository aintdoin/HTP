import pandas as pd
import os
from pandas import DataFrame
from typing import Optional
from paths import data_path
from utils.func import extract_before_parenthesis


class Accommodations:
    def __init__(self, path=None):
        self.path = path or data_path("accommodations", "clean_accommodations_2022.csv")
        self.data = pd.read_csv(self.path).dropna()[['NAME','price','room type', 'house_rules', 'minimum nights', 'maximum occupancy', 'review rate number', 'city']]
        if os.environ.get("TRAVELPLANNER_VERBOSE_TOOLS") == "1":
            print("Accommodations loaded.")

    def load_db(self):
        self.data = pd.read_csv(self.path).dropna()

    def run(self,
            city: str,
            ) -> DataFrame:
        """Search for accommodations by city."""
        results = self.data[self.data["city"] == city]
        if len(results) == 0:
            return "There is no attraction in this city."
        
        return results
    
    def run_for_annotation(self,
            city: str,
            ) -> DataFrame:
        """Search for accommodations by city."""
        results = self.data[self.data["city"] == extract_before_parenthesis(city)]
        return results
