from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

DATA_PATH = DATA_DIR / "inventory.csv"
MODEL_PATH = MODEL_DIR / "model.joblib"
FEATURES_PATH = MODEL_DIR / "features.json"

RANDOM_STATE = 42
N_SAMPLES = 10000
MISPLACEMENT_RATE = 0.12
TEST_SIZE = 0.2

ZONES = tuple(("A", "B", "C", "D", "E"))
CATEGORIES = tuple(("electronics", "apparel", "grocery", "toys", "books"))
VELOCITIES = tuple(("slow", "medium", "fast"))