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

BOUNDS = {
    "pressure":   (870, 1050),   # hPa
    "humidity":   (0, 100),      # %
    "temp":       (250, 325),    # Kelvin, -23 til 52 C
    "wind_deg":   (0, 360),      # deg
    "clouds_all": (0, 100),      # %
    "rain_1h":    (0, 100),      # mm/t
}

TARGET = "price actual"

TEST_START = "2018-01-01"       # test = whole of 2018, train = 2015-2017 (chronological split)

CAP_VARS = ["pressure", "wind_speed"]   # unbounded weather measurements with implausible tails left after BOUNDS
CAP_Q    = (0.01, 0.99)
