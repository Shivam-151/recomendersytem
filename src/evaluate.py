"""
src/matrix_factorization.py
==============================
Matrix Factorization via SVD (Singular Value Decomposition).

Unlike neighborhood-based CF (user-based/item-based), SVD learns latent
factor vectors for every user and item by minimizing prediction error
via Stochastic Gradient Descent (this is Simon Funk's SVD formulation,
as used in the Netflix Prize and implemented by the `surprise` library
— not classical linear-algebra SVD, which can't handle missing values).

Why this matters vs. neighborhood CF:
    - Scales far better: no need to compute full user-user or
      item-item similarity matrices
    - Captures latent structure (e.g. "genre affinity") rather than
      only ever comparing users/items directly
    - Generally the strongest of the three CF approaches here, which
      is why it's evaluated separately in evaluate.py

Run directly:
    python src/matrix_factorization.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    TRAIN_FILE,
    MODELS_DIR,
    RATING_SCALE,
    SVD_N_FACTORS,
    SVD_N_EPOCHS,
    SVD_LR,
    SVD_REG,
    RANDOM_SEED,
    get_logger,
)

logger = get_logger(__name__)

SVD_MODEL_PATH = MODELS_DIR / "svd_model.pkl"


class SVDRecommender:
    """
    Wraps surprise's SVD implementation for training, predicting, and
    generating top-N recommendations on explicit-feedback data.
    """

    def __init__(
        self,
        n_factors: int = SVD_N_FACTORS,
        n_epochs: int = SVD_N_EPOCHS,
        lr: float = SVD_LR,
        reg: float = SVD_REG,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg

        self.model: SVD | None = None
        self.trainset = None
        self.rated_items_by_user: dict = {}
        self.all_item_ids: list = []

    # ------------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame):
        """Trains SVD on explicit ratings only (implicit rows have no rating to fit)."""
        explicit = train_df[train_df["feedback_type"] == "explicit"][
            ["user_id", "item_id", "rating"]
        ].copy()

        logger.info("Training SVD on %d explicit ratings ...", len(explicit))

        reader = Reader(rating_scale=RATING_SCALE)
        data = Dataset.load_from_df(explicit, reader)
        self.trainset = data.build_full_trainset()

        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr,
            reg_all=self.reg,
            random_state=RANDOM_SEED,
        )
        self.model.fit(self.trainset)

        # Cache what each user has already rated, so recommend() can
        # exclude already-seen items without recomputing this every call
        self.rated_items_by_user = (
            explicit.groupby("user_id")["item_id"].apply(set).to_dict()
        )
        self.all_item_ids = explicit["item_id"].unique().tolist()

        logger.info(
            "SVD trained: %d factors, %d epochs, %d users, %d items",
            self.n_factors, self.n_epochs,
            self.trainset.n_users, self.trainset.n_items,
        )
        return self

    # ------------------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------------------
    def predict(self, user_id: str, item_id: str) -> float:
        """
        Predicts a rating for (user_id, item_id). Falls back gracefully
        to the trainset's global mean for unseen users/items, which is
        `surprise`'s built-in behaviour for cold-start cases.
        """
        pred = self.model.predict(user_id, item_id)
        return float(pred.est)

    # ------------------------------------------------------------------
    # TOP-N RECOMMENDATIONS
    # ------------------------------------------------------------------
    def recommend(self, user_id: str, n: int = 10) -> pd.DataFrame:
        """Returns the top-n unrated items for a user, ranked by predicted rating."""
        rated = self.rated_items_by_user.get(user_id, set())
        candidates = [i for i in self.all_item_ids if i not in rated]

        scored = [(item_id, self.predict(user_id, item_id)) for item_id in candidates]
        result = pd.DataFrame(scored, columns=["item_id", "predicted_rating"])
        result = result.sort_values("predicted_rating", ascending=False).head(n).reset_index(drop=True)
        return result

    # ------------------------------------------------------------------
    # SAVE / LOAD
    # ------------------------------------------------------------------
    def save(self, path: Path = SVD_MODEL_PATH):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("SVD recommender saved to %s", path)

    @staticmethod
    def load(path: Path = SVD_MODEL_PATH) -> "SVDRecommender":
        return joblib.load(path)


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    svd = SVDRecommender().fit(train_df)
    svd.save()

    sample_user = train_df["user_id"].iloc[0]
    print(f"\n✅ SVD model trained and saved to {SVD_MODEL_PATH}")
    print(f"Latent factors: {svd.n_factors}, Epochs: {svd.n_epochs}")

    print(f"\nTop 10 recommendations for {sample_user} (SVD):")
    print(svd.recommend(sample_user, n=10))

    # Quick sanity check: predicted rating for a specific known pair
    sample_item = train_df["item_id"].iloc[0]
    pred = svd.predict(sample_user, sample_item)
    print(f"\nSample prediction — user={sample_user}, item={sample_item}: {pred:.2f}")


if __name__ == "__main__":
    main()