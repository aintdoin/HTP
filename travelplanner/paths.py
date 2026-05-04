from pathlib import Path


TRAVELPLANNER_ROOT = Path(__file__).resolve().parent
DATABASE_DIR = TRAVELPLANNER_ROOT / "database"
OUTPUT_DIR = TRAVELPLANNER_ROOT / "outputs"


def data_path(*parts: str) -> Path:
    return DATABASE_DIR.joinpath(*parts)


def output_path(*parts: str) -> Path:
    return OUTPUT_DIR.joinpath(*parts)
