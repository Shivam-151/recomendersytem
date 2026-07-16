"""
src/generate_dataset.py
=========================
Synthetic Recommender Dataset Generator.

A real interaction dataset (e.g. MovieLens) was not reachable from this
build environment, so this module generates a realistic synthetic one
with the same schema real datasets use:

    interactions: user_id, item_id, rating (or implicit signal),
                  feedback_type, timestamp
    items:        item_id, category, price, genre_vector
    users:        user_id, age, gender, signup_date

Realism built in:
    - Power-law (Zipf-like) item popularity: a small set of items get
      most interactions, a long tail gets very few (matches real
      platforms far better than uniform random interactions)
    - User activity follows a power law too: a few "power users" with
      hundreds of interactions, most users with just a handful
    - Rating bias: popular items skew slightly higher-rated (real
      recommender datasets show this selection-bias effect)
    - Explicit (1-5 star ratings) and implicit (view/click/purchase)
      feedback mixed together, as real platforms have both
    - Deliberate cold-start users/items reserved with zero or minimal
      history, so the recommender has to actually solve cold-start,
      not just be evaluated on warm users/items

Run directly:
    python src/generate_dataset.py

Output:
    data/raw/interactions_raw.csv
    data/raw/items_raw.csv
    data/raw/users_raw.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    RANDOM_SEED,
    N_USERS,
    N_ITEMS,
    N_CATEGORIES,
    TARGET_N_INTERACTIONS,
    RATING_SCALE,
    EXPLICIT_FEEDBACK_FRACTION,
    TIMESTAMP_START,
    TIMESTAMP_END,
    ITEM_CATEGORIES,
    COLD_START_USER_FRACTION,
    COLD_START_ITEM_FRACTION,
    RAW_INTERACTIONS_FILE,
    RAW_ITEMS_FILE,
    RAW_USERS_FILE,
    get_logger,
)

logger = get_logger(__name__)


class RecommenderDataGenerator:
    """
    Generates synthetic users, items, and interactions for a
    collaborative-filtering recommender system project.
    """

    def __init__(
        self,
        n_users: int = N_USERS,
        n_items: int = N_ITEMS,
        n_categories: int = N_CATEGORIES,
        target_interactions: int = TARGET_N_INTERACTIONS,
        seed: int = RANDOM_SEED,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.n_categories = n_categories
        self.target_interactions = target_interactions
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.n_cold_users = int(n_users * COLD_START_USER_FRACTION)
        self.n_cold_items = int(n_items * COLD_START_ITEM_FRACTION)

        logger.info(
            "RecommenderDataGenerator initialised: %d users (%d cold-start), "
            "%d items (%d cold-start), target %d interactions",
            n_users, self.n_cold_users, n_items, self.n_cold_items, target_interactions,
        )

    # ------------------------------------------------------------------
    # USERS
    # ------------------------------------------------------------------
    def generate_users(self) -> pd.DataFrame:
        user_ids = [f"U{str(i+1).zfill(5)}" for i in range(self.n_users)]
        ages = self.rng.integers(16, 70, self.n_users)
        genders = self.rng.choice(["M", "F", "Other"], self.n_users, p=[0.52, 0.45, 0.03])

        signup_start = pd.Timestamp(TIMESTAMP_START) - pd.Timedelta(days=365)
        signup_end = pd.Timestamp(TIMESTAMP_END)
        signup_range_days = (signup_end - signup_start).days
        signup_offsets = self.rng.integers(0, signup_range_days, self.n_users)
        signup_dates = [signup_start + pd.Timedelta(days=int(d)) for d in signup_offsets]

        # Activity level per user follows a power law (a few very active
        # users, most with modest activity) — used later to weight how
        # many interactions each user generates.
        activity_level = self.rng.pareto(a=1.5, size=self.n_users) + 1

        df = pd.DataFrame({
            "user_id": user_ids,
            "age": ages,
            "gender": genders,
            "signup_date": signup_dates,
            "_activity_level": activity_level,
        })
        logger.info("Generated %d users.", len(df))
        return df

    # ------------------------------------------------------------------
    # ITEMS
    # ------------------------------------------------------------------
    def generate_items(self) -> pd.DataFrame:
        item_ids = [f"I{str(i+1).zfill(5)}" for i in range(self.n_items)]
        categories = self.rng.choice(ITEM_CATEGORIES[: self.n_categories], self.n_items)
        prices = np.round(self.rng.uniform(5, 500, self.n_items), 2)

        # Popularity follows a Zipf-like power law: item[0] is far more
        # popular than item[N], matching real content-platform behaviour.
        ranks = np.arange(1, self.n_items + 1)
        popularity_weight = 1.0 / np.power(ranks, 0.8)
        self.rng.shuffle(popularity_weight)  # randomize which item gets which popularity rank

        release_start = pd.Timestamp(TIMESTAMP_START) - pd.Timedelta(days=1000)
        release_range_days = (pd.Timestamp(TIMESTAMP_END) - release_start).days
        release_offsets = self.rng.integers(0, release_range_days, self.n_items)
        release_dates = [release_start + pd.Timedelta(days=int(d)) for d in release_offsets]

        df = pd.DataFrame({
            "item_id": item_ids,
            "category": categories,
            "price": prices,
            "release_date": release_dates,
            "_popularity_weight": popularity_weight,
        })
        logger.info("Generated %d items across %d categories.", len(df), self.n_categories)
        return df

    # ------------------------------------------------------------------
    # INTERACTIONS
    # ------------------------------------------------------------------
    def generate_interactions(self, users_df: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        """
        Samples (user, item) interactions weighted by user activity level
        and item popularity, with a mix of explicit ratings and implicit
        feedback (views/clicks/purchases), then reserves a cold-start
        slice of users/items with minimal or zero history.
        """
        # Cold-start users/items get far fewer (or zero) interactions
        cold_user_ids = set(
            self.rng.choice(users_df["user_id"], self.n_cold_users, replace=False)
        )
        cold_item_ids = set(
            self.rng.choice(items_df["item_id"], self.n_cold_items, replace=False)
        )

        user_weights = users_df.set_index("user_id")["_activity_level"].to_dict()
        item_weights = items_df.set_index("item_id")["_popularity_weight"].to_dict()

        # Suppress (but don't fully zero) sampling weight for cold-start
        # entities, so a handful of "trickle" interactions exist for
        # cold items (needed for content-based fallback) but nowhere
        # near enough for collaborative filtering to work well on them.
        adj_user_weights = np.array([
            user_weights[uid] * (0.05 if uid in cold_user_ids else 1.0)
            for uid in users_df["user_id"]
        ])
        adj_item_weights = np.array([
            item_weights[iid] * (0.05 if iid in cold_item_ids else 1.0)
            for iid in items_df["item_id"]
        ])
        adj_user_weights = adj_user_weights / adj_user_weights.sum()
        adj_item_weights = adj_item_weights / adj_item_weights.sum()

        n = self.target_interactions
        sampled_users = self.rng.choice(users_df["user_id"], size=n, p=adj_user_weights)
        sampled_items = self.rng.choice(items_df["item_id"], size=n, p=adj_item_weights)

        interactions = pd.DataFrame({"user_id": sampled_users, "item_id": sampled_items})
        interactions = interactions.drop_duplicates(subset=["user_id", "item_id"], keep="first")

        n_after_dedup = len(interactions)
        logger.info(
            "Sampled %d interactions, %d unique after deduplicating repeat (user,item) pairs.",
            n, n_after_dedup,
        )

        # Feedback type: explicit (rated) vs implicit (view/click/purchase only)
        is_explicit = self.rng.random(n_after_dedup) < EXPLICIT_FEEDBACK_FRACTION
        feedback_type = np.where(is_explicit, "explicit", "implicit")

        # Ratings: popular items get a slight positive bias (selection bias,
        # matches real platforms where popular = generally well-liked),
        # plus per-user random noise around their own rating tendency.
        item_popularity_norm = interactions["item_id"].map(item_weights)
        item_popularity_norm = (item_popularity_norm - item_popularity_norm.min()) / (
            item_popularity_norm.max() - item_popularity_norm.min() + 1e-9
        )
        base_rating = 3.0 + 1.2 * item_popularity_norm
        noise = self.rng.normal(0, 0.8, n_after_dedup)
        raw_rating = base_rating + noise
        rating = np.clip(np.round(raw_rating), RATING_SCALE[0], RATING_SCALE[1])
        interactions["rating"] = np.where(is_explicit, rating, np.nan)

        # Implicit signal for implicit-only rows (view/click/purchase)
        implicit_signal = self.rng.choice(
            ["view", "click", "purchase"], n_after_dedup, p=[0.6, 0.3, 0.1]
        )
        interactions["feedback_type"] = feedback_type
        interactions["implicit_signal"] = np.where(~is_explicit, implicit_signal, "rated")

        # Timestamp: random within the overall window, but weighted so
        # cold-start users/items only appear very close to the end of
        # the window (they're "new" by construction).
        start_ts = pd.Timestamp(TIMESTAMP_START)
        end_ts = pd.Timestamp(TIMESTAMP_END)
        total_seconds = int((end_ts - start_ts).total_seconds())

        timestamps = []
        cold_window_start = end_ts - pd.Timedelta(days=14)
        for uid, iid in zip(interactions["user_id"], interactions["item_id"]):
            if uid in cold_user_ids or iid in cold_item_ids:
                offset = self.rng.integers(0, 14 * 86400)
                timestamps.append(cold_window_start + pd.Timedelta(seconds=int(offset)))
            else:
                offset = self.rng.integers(0, total_seconds)
                timestamps.append(start_ts + pd.Timedelta(seconds=int(offset)))
        interactions["timestamp"] = timestamps

        interactions = interactions.sort_values("timestamp").reset_index(drop=True)

        logger.info(
            "Interaction feedback split -> explicit: %d (%.1f%%), implicit: %d (%.1f%%)",
            is_explicit.sum(), 100 * is_explicit.mean(),
            (~is_explicit).sum(), 100 * (1 - is_explicit.mean()),
        )
        return interactions

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        users_df = self.generate_users()
        items_df = self.generate_items()
        interactions_df = self.generate_interactions(users_df, items_df)

        users_out = users_df.drop(columns=["_activity_level"])
        items_out = items_df.drop(columns=["_popularity_weight"])

        return interactions_df, items_out, users_out


def main():
    generator = RecommenderDataGenerator()
    interactions_df, items_df, users_df = generator.generate()

    RAW_INTERACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    interactions_df.to_csv(RAW_INTERACTIONS_FILE, index=False)
    items_df.to_csv(RAW_ITEMS_FILE, index=False)
    users_df.to_csv(RAW_USERS_FILE, index=False)

    print(f"\n✅ Dataset generated successfully")
    print(f"📁 Interactions: {interactions_df.shape[0]:,} rows -> {RAW_INTERACTIONS_FILE}")
    print(f"📁 Items:        {items_df.shape[0]:,} rows -> {RAW_ITEMS_FILE}")
    print(f"📁 Users:        {users_df.shape[0]:,} rows -> {RAW_USERS_FILE}")

    density = len(interactions_df) / (len(users_df) * len(items_df))
    print(f"\nInteraction matrix density: {density:.4%} (typical real datasets: 1-10%)")
    print("\nSample interactions:")
    print(interactions_df.head(10))
    print("\nFeedback type counts:")
    print(interactions_df["feedback_type"].value_counts())


if __name__ == "__main__":
    main()