
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Season configuration
TARGET_YEAR = 2026
START_YEAR = 2018
TEST_YEAR = TARGET_YEAR - 1

TARGET_CIRCUIT = "yas_marina"
TARGET_ROUND = 23


# API configuration
ERGAST_LIMIT = 100


assert TARGET_YEAR >= 2022, (
    "Choose 2022 or later to leave enough training history."
)
