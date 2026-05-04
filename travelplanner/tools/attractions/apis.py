import pandas as pd
import os
from pandas import DataFrame
from typing import Optional
from paths import data_path
from utils.func import extract_before_parenthesis


class Attractions:
    def __init__(self, path=None):
        self.path = path or data_path("attractions", "attractions.csv")
        self.data = pd.read_csv(self.path).dropna()[['Name','Latitude','Longitude','Address','Phone','Website',"City"]]
        if os.environ.get("TRAVELPLANNER_VERBOSE_TOOLS") == "1":
            print("Attractions loaded.")

    def load_db(self):
        self.data = pd.read_csv(self.path)

    def run(self,
            city: str,
            ) -> DataFrame:
        """Search for Accommodations by city and date."""
        results = self.data[self.data["City"] == city]
        # the results should show the index
        results = results.reset_index(drop=True)
        if len(results) == 0:
            return "There is no attraction in this city."
        return results  
      
    def run_for_annotation(self,
            city: str,
            ) -> DataFrame:
        """Search for Accommodations by city and date."""
        results = self.data[self.data["City"] == extract_before_parenthesis(city)]
        # the results should show the index
        results = results.reset_index(drop=True)
        return results
