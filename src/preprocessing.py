"""
src/preprocessing.py
======================
Data Preprocessing Module.

Takes the raw interactions/items/users files and produces train/val/test
splits ready for model training and evaluation:

    - Merges interactions with item and user metadata
    - Validates and cleans dtypes (timestamps, ratings, IDs)
    - Splits using a TEMPORAL HOLDOUT (not random shuffling) — this
      matters for recommenders: a random split would leak "future"
      interactions into training and make offline evaluation
      unrealistically optimistic, since in production you can only ever
      train on the past to predict the future
    - Reports how many users/items in val/test never appeared in train
      (the cold-start slice deliberately built into the synthetic data)

Run directly:
    python src/preprocessing.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    RAW_INTERACTIONS_FILE,
    RAW_ITEMS_FILE,
    RAW_USERS_FILE,
    PROCESSED_INTERACTIONS_FILE,
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
    TRAIN_FRACTION,
    VAL_FRACTION,
    TEST_FRACTION,
    get_logger,
)

logger = get_logger(__name__)


class InteractionPreprocessor:
    """
    Cleans and merges the raw users/items/interactions files, then
    produces a chronological train/val/test split.
    """

    def __init__(
        self,
        interactions_path: Path = RAW_INTERACTIONS_FILE,
        items_path: Path = RAW_ITEMS_FILE,
        users_path: Path = RAW_USERS_FILE,
    ):
        self.interactions_path = interactions_path
        self.items_path = items_path
        self.users_path = users_path

        self.interactions: pd.DataFrame | None = None
        self.items: pd.DataFrame | None = None
        self.users: pd.DataFrame | None = None
        self.merged: pd.DataFrame | None = None

        self.report: dict = {}

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self):
        try:
            logger.info("Loading raw files ...")
            self.interactions = pd.read_csv(self.interactions_path, parse_dates=["timestamp"])
            self.items = pd.read_csv(self.items_path, parse_dates=["release_date"])
            self.users = pd.read_csv(self.users_path, parse_dates=["signup_date"])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Raw data files not found. Run src/generate_dataset.py first."
            ) from exc

        logger.info(
            "Loaded: %d interactions, %d items, %d users",
            len(self.interactions), len(self.items), len(self.users),
        )

    # ------------------------------------------------------------------
    # CLEANING
    # ------------------------------------------------------------------
    def clean(self) -> pd.DataFrame:
        """
        Validates dtypes and drops structurally invalid rows (e.g. an
        interaction referencing a user_id/item_id that doesn't exist in
        the users/items tables — shouldn't happen with synthetic data,
        but this guard matters a lot for real, messier datasets).
        """
        df = self.interactions.copy()

        before = len(df)
        valid_users = set(self.users["user_id"])
        valid_items = set(self.items["item_id"])
        df = df[df["user_id"].isin(valid_users) & df["item_id"].isin(valid_items)]
        dropped_invalid_refs = before - len(df)

        before = len(df)
        df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
        dropped_dupes = before - len(df)

        # Rating should only be present for explicit feedback rows
        inconsistent = df[
            ((df["feedback_type"] == "explicit") & df["rating"].isna())
            | ((df["feedback_type"] == "implicit") & df["rating"].notna())
        ]
        if len(inconsistent) > 0:
            logger.warning(
                "%d rows have inconsistent feedback_type/rating pairing; dropping them.",
                len(inconsistent),
            )
            df = df.drop(inconsistent.index)

        self.report["dropped_invalid_references"] = dropped_invalid_refs
        self.report["dropped_duplicates"] = dropped_dupes
        self.report["dropped_inconsistent_feedback"] = len(inconsistent)

        logger.info(
            "Cleaning: dropped %d invalid refs, %d duplicates, %d inconsistent feedback rows",
            dropped_invalid_refs, dropped_dupes, len(inconsistent),
        )

        self.interactions = df.sort_values("timestamp").reset_index(drop=True)
        return self.interactions

    # ------------------------------------------------------------------
    # MERGE
    # ------------------------------------------------------------------
    def merge(self) -> pd.DataFrame:
        """Joins interactions with item and user metadata for feature-rich modeling later."""
        df = self.interactions.merge(
            self.items, on="item_id", how="left"
        ).merge(
            self.users, on="user_id", how="left"
        )
        self.merged = df
        logger.info("Merged dataset shape: %s", df.shape)
        return df

    # ------------------------------------------------------------------
    # TEMPORAL SPLIT
    # ------------------------------------------------------------------
    def temporal_split(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits chronologically by timestamp: the earliest TRAIN_FRACTION
        of interactions become train, the next VAL_FRACTION become
        validation, and the most recent TEST_FRACTION become test.

        This is a temporal HOLDOUT rather than a random split, which
        matters because a recommender evaluated on a random split would
        implicitly be allowed to "see the future" during training —
        unrealistic for a production system that can only ever train
        on interactions that happened before the point of prediction.
        """
        df = self.merged.sort_values("timestamp").reset_index(drop=True)
        n = len(df)

        train_end = int(n * TRAIN_FRACTION)
        val_end = train_end + int(n * VAL_FRACTION)

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]

        logger.info(
            "Temporal split -> train: %d (%s to %s), val: %d (%s to %s), test: %d (%s to %s)",
            len(train_df), train_df["timestamp"].min(), train_df["timestamp"].max(),
            len(val_df), val_df["timestamp"].min(), val_df["timestamp"].max(),
            len(test_df), test_df["timestamp"].min(), test_df["timestamp"].max(),
        )

        # Cold-start diagnostics: how many val/test users or items were
        # never seen during train (this is the real challenge a
        # recommender has to handle, not an edge case to ignore)
        train_users = set(train_df["user_id"])
        train_items = set(train_df["item_id"])

        val_cold_users = set(val_df["user_id"]) - train_users
        val_cold_items = set(val_df["item_id"]) - train_items
        test_cold_users = set(test_df["user_id"]) - train_users
        test_cold_items = set(test_df["item_id"]) - train_items

        self.report["cold_start"] = {
            "val_cold_users": len(val_cold_users),
            "val_cold_items": len(val_cold_items),
            "test_cold_users": len(test_cold_users),
            "test_cold_items": len(test_cold_items),
        }
        logger.info("Cold-start diagnostics: %s", self.report["cold_start"])

        return train_df, val_df, test_df

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        self.load()
        self.clean()
        self.merge()
        train_df, val_df, test_df = self.temporal_split()

        PROCESSED_INTERACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.merged.to_csv(PROCESSED_INTERACTIONS_FILE, index=False)
        train_df.to_csv(TRAIN_FILE, index=False)
        val_df.to_csv(VAL_FILE, index=False)
        test_df.to_csv(TEST_FILE, index=False)

        logger.info("Saved processed dataset and train/val/test splits.")
        return train_df, val_df, test_df


def main():
    preprocessor = InteractionPreprocessor()
    train_df, val_df, test_df = preprocessor.run()

    print(f"\n✅ Preprocessing complete")
    print(f"📁 Train: {len(train_df):,} rows -> {TRAIN_FILE}")
    print(f"📁 Val:   {len(val_df):,} rows -> {VAL_FILE}")
    print(f"📁 Test:  {len(test_df):,} rows -> {TEST_FILE}")

    print("\nCleaning report:")
    for k, v in preprocessor.report.items():
        if k != "cold_start":
            print(f"  {k}: {v}")

    print("\nCold-start diagnostics (users/items in val/test never seen in train):")
    for k, v in preprocessor.report["cold_start"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()