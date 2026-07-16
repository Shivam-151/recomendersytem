"""
src/collaborative_filtering.py
=================================
User-Based and Item-Based Collaborative Filtering.

Builds a user-item rating matrix from EXPLICIT feedback only (implicit
signals like views/clicks don't carry a preference magnitude, so mixing
them into a ratings matrix would distort similarity calculations), then
implements two classic neighborhood-based CF approaches:

    - User-Based CF: "users similar to you also liked ..."
      Predicts a user's rating for an item as a similarity-weighted
      average of ratings from the K most similar OTHER users who rated
      that same item.

    - Item-Based CF: "since you liked X, you might like Y"
      Predicts a user's rating for an item as a similarity-weighted
      average of the user's OWN ratings for the K most similar items.

Similarity is computed with mean-centered cosine similarity (i.e.
Pearson-like), which corrects for the fact that some users/items just
have systematically higher or lower average ratings.

Run directly:
    python src/collaborative_filtering.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import TRAIN_FILE, KNN_K, get_logger

logger = get_logger(__name__)


class CollaborativeFiltering:
    """
    Shared base for user-based and item-based neighborhood CF, built on
    a dense user-item ratings matrix (explicit ratings only).
    """

    def __init__(self, k_neighbors: int = KNN_K):
        self.k_neighbors = k_neighbors

        self.user_item_matrix: pd.DataFrame | None = None   # raw ratings, NaN = unrated
        self.filled_matrix: np.ndarray | None = None         # 0-filled for similarity calc
        self.user_means: pd.Series | None = None
        self.item_means: pd.Series | None = None

        self.user_similarity: pd.DataFrame | None = None
        self.item_similarity: pd.DataFrame | None = None

        self.user_ids: list = []
        self.item_ids: list = []

    # ------------------------------------------------------------------
    # BUILD THE RATINGS MATRIX
    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame):
        """Builds the user-item ratings matrix and both similarity matrices."""
        explicit = train_df[train_df["feedback_type"] == "explicit"].copy()
        logger.info(
            "Building user-item matrix from %d explicit ratings (out of %d total interactions)",
            len(explicit), len(train_df),
        )

        matrix = explicit.pivot_table(
            index="user_id", columns="item_id", values="rating", aggfunc="mean"
        )
        self.user_item_matrix = matrix
        self.user_ids = matrix.index.tolist()
        self.item_ids = matrix.columns.tolist()

        self.user_means = matrix.mean(axis=1)
        self.item_means = matrix.mean(axis=0)

        logger.info("User-item matrix shape: %s (users x items)", matrix.shape)

        # Mean-center per user (row), fill remaining NaN with 0 so cosine
        # similarity treats "unrated" as neutral rather than a real value
        centered = matrix.sub(self.user_means, axis=0).fillna(0)
        self.filled_matrix = centered.values

        self._compute_user_similarity(centered)
        self._compute_item_similarity(centered)

        return self

    def _compute_user_similarity(self, centered: pd.DataFrame):
        sim = cosine_similarity(centered.values)
        self.user_similarity = pd.DataFrame(sim, index=self.user_ids, columns=self.user_ids)
        logger.info("Computed user-user similarity matrix: %s", self.user_similarity.shape)

    def _compute_item_similarity(self, centered: pd.DataFrame):
        sim = cosine_similarity(centered.values.T)
        self.item_similarity = pd.DataFrame(sim, index=self.item_ids, columns=self.item_ids)
        logger.info("Computed item-item similarity matrix: %s", self.item_similarity.shape)

    # ------------------------------------------------------------------
    # USER-BASED PREDICTION
    # ------------------------------------------------------------------
    def predict_user_based(self, user_id: str, item_id: str) -> float | None:
        """
        Predicts user_id's rating for item_id as a similarity-weighted
        average of the k most similar users' (mean-centered) ratings for
        that item, added back to user_id's own mean rating.
        Returns None if there's not enough neighbor data to predict.
        """
        if user_id not in self.user_ids or item_id not in self.item_ids:
            return None

        item_ratings = self.user_item_matrix[item_id]
        raters = item_ratings.dropna().index
        raters = [u for u in raters if u != user_id]
        if not raters:
            return None

        sims = self.user_similarity.loc[user_id, raters]
        top_k = sims.sort_values(ascending=False).head(self.k_neighbors)
        top_k = top_k[top_k > 0]  # ignore non-positive similarity neighbors
        if top_k.empty:
            return None

        neighbor_ratings = item_ratings.loc[top_k.index]
        neighbor_centered = neighbor_ratings - self.user_means.loc[top_k.index]

        weighted_sum = (top_k.values * neighbor_centered.values).sum()
        sim_sum = np.abs(top_k.values).sum()
        if sim_sum == 0:
            return None

        prediction = self.user_means.loc[user_id] + weighted_sum / sim_sum
        return float(np.clip(prediction, 1, 5))

    # ------------------------------------------------------------------
    # ITEM-BASED PREDICTION
    # ------------------------------------------------------------------
    def predict_item_based(self, user_id: str, item_id: str) -> float | None:
        """
        Predicts user_id's rating for item_id as a similarity-weighted
        average of user_id's own ratings for the k most similar OTHER
        items they've rated.
        """
        if user_id not in self.user_ids or item_id not in self.item_ids:
            return None

        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings.dropna().index
        rated_items = [i for i in rated_items if i != item_id]
        if not rated_items:
            return None

        sims = self.item_similarity.loc[item_id, rated_items]
        top_k = sims.sort_values(ascending=False).head(self.k_neighbors)
        top_k = top_k[top_k > 0]
        if top_k.empty:
            return None

        neighbor_ratings = user_ratings.loc[top_k.index]
        weighted_sum = (top_k.values * neighbor_ratings.values).sum()
        sim_sum = np.abs(top_k.values).sum()
        if sim_sum == 0:
            return None

        prediction = weighted_sum / sim_sum
        return float(np.clip(prediction, 1, 5))

    # ------------------------------------------------------------------
    # TOP-N RECOMMENDATIONS
    # ------------------------------------------------------------------
    def recommend(self, user_id: str, n: int = 10, method: str = "item") -> pd.DataFrame:
        """
        Returns the top-n unrated items for a user, ranked by predicted
        rating. method="user" -> user-based CF, method="item" -> item-based CF.
        """
        if user_id not in self.user_ids:
            logger.warning("User %s not found in training matrix (cold-start).", user_id)
            return pd.DataFrame(columns=["item_id", "predicted_rating"])

        rated = set(self.user_item_matrix.loc[user_id].dropna().index)
        candidates = [i for i in self.item_ids if i not in rated]

        predict_fn = self.predict_user_based if method == "user" else self.predict_item_based

        scored = []
        for item_id in candidates:
            pred = predict_fn(user_id, item_id)
            if pred is not None:
                scored.append((item_id, pred))

        result = pd.DataFrame(scored, columns=["item_id", "predicted_rating"])
        result = result.sort_values("predicted_rating", ascending=False).head(n).reset_index(drop=True)
        return result


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    cf = CollaborativeFiltering().fit(train_df)

    sample_user = cf.user_ids[0]
    print(f"\n✅ Collaborative filtering models fitted.")
    print(f"User-item matrix: {cf.user_item_matrix.shape[0]} users x {cf.user_item_matrix.shape[1]} items")

    print(f"\nTop 10 recommendations for {sample_user} (Item-Based CF):")
    print(cf.recommend(sample_user, n=10, method="item"))

    print(f"\nTop 10 recommendations for {sample_user} (User-Based CF):")
    print(cf.recommend(sample_user, n=10, method="user"))


if __name__ == "__main__":
    main()