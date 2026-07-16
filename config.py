"""
config.py
==========
Central configuration file for the Recommender System project.

Every module imports paths, constants, and logging setup from here
instead of hardcoding values, so the project is reproducible and easy
to hand off / evaluate.
"""

import logging
from pathlib import Path

# ------------------------------------------------------------------
# BASE PATHS
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
LOGS_DIR = BASE_DIR / "logs"

for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# FILE NAMES
# ------------------------------------------------------------------
RAW_INTERACTIONS_FILE = RAW_DATA_DIR / "interactions_raw.csv"
RAW_ITEMS_FILE = RAW_DATA_DIR / "items_raw.csv"
RAW_USERS_FILE = RAW_DATA_DIR / "users_raw.csv"

PROCESSED_INTERACTIONS_FILE = PROCESSED_DATA_DIR / "interactions_processed.csv"
TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
VAL_FILE = PROCESSED_DATA_DIR / "val.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test.csv"

MODEL_COMPARISON_FILE = REPORTS_DIR / "model_comparison.csv"
TOP_N_RECOMMENDATIONS_FILE = REPORTS_DIR / "top_n_recommendations.csv"

# ------------------------------------------------------------------
# SYNTHETIC DATASET GENERATION SETTINGS
# ------------------------------------------------------------------
# No real dataset (e.g. MovieLens) was reachable in this build
# environment, so a realistic synthetic interaction dataset is
# generated instead, matching the same schema real datasets use
# (user_id, item_id, rating, timestamp [, item/user metadata]).
# See README for how to swap in a real dataset (e.g. MovieLens 100k)
# on your own machine without changing any downstream code.
RANDOM_SEED = 42

N_USERS = 2000
N_ITEMS = 800
N_CATEGORIES = 10
TARGET_N_INTERACTIONS = 150_000     # explicit + implicit combined
SPARSITY_TARGET = TARGET_N_INTERACTIONS / (N_USERS * N_ITEMS)  # ~9.4% density

RATING_SCALE = (1, 5)
EXPLICIT_FEEDBACK_FRACTION = 0.55    # remaining are implicit-only (views/clicks)

TIMESTAMP_START = "2023-01-01"
TIMESTAMP_END = "2024-12-31"

ITEM_CATEGORIES = [
    "Action", "Comedy", "Drama", "Sci-Fi", "Romance",
    "Thriller", "Documentary", "Animation", "Horror", "Fantasy",
]

# Cold-start simulation: fraction of users/items that appear only in
# the test split with zero (or near-zero) training history
COLD_START_USER_FRACTION = 0.05
COLD_START_ITEM_FRACTION = 0.05

# ------------------------------------------------------------------
# TRAIN / VAL / TEST SPLIT (temporal holdout, not random)
# ------------------------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# ------------------------------------------------------------------
# MODEL SETTINGS
# ------------------------------------------------------------------
SVD_N_FACTORS = 50
SVD_N_EPOCHS = 20
SVD_LR = 0.005
SVD_REG = 0.02

KNN_K = 40  # number of neighbors for user/item-based CF

# ------------------------------------------------------------------
# EVALUATION SETTINGS
# ------------------------------------------------------------------
K_VALUES = [5, 10, 20]           # for Precision@k, Recall@k, NDCG@k
RELEVANCE_THRESHOLD = 4          # rating >= this counts as "relevant" for ranking metrics

# ------------------------------------------------------------------
# LOGGING SETUP
# ------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    """Returns a configured logger writing to console + logs/project.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOGS_DIR / "project.log")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger
    