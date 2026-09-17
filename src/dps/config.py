from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR      = PROJECT_ROOT / "datasets"
RAW_DIR       = DATA_DIR / "raw"
INTERIM_DIR   = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

ENERGY_CSV  = RAW_DIR / "energy_dataset.csv"
WEATHER_CSV = RAW_DIR / "weather_features.csv"


WEATHER_NUM = ["temp", "pressure", "humidity", "wind_speed",
               "wind_deg", "rain_1h", "clouds_all"]

RANDOM_STATE = 52
