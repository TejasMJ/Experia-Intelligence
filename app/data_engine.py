
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "amazon_feedback_intelligence.csv"
EMBEDDINGS_PATH = PROJECT_ROOT / "artifacts" / "embeddings" / "feedback_embeddings.npy"
CLUSTER_MODEL_PATH = PROJECT_ROOT / "artifacts" / "clustering" / "semantic_cluster_model.joblib"
GENAI_OUTPUTS_PATH = PROJECT_ROOT / "artifacts" / "genai" / "genai_experiment_outputs.json"
EVALUATION_SCORES_PATH = PROJECT_ROOT / "artifacts" / "genai" / "genai_evaluation_scores.csv"
EXPERIMENT_SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "genai" / "genai_experiment_summary.csv"
DIMENSION_SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "genai" / "genai_dimension_summary.csv"


class DataEngine:
    """Load and provide access to Experia Intelligence project artifacts."""

    def __init__(self):
        self.df = None
        self.embeddings = None
        self.cluster_model = None
        self.genai_outputs = {}
        self.evaluation_scores = None
        self.experiment_summary = None
        self.dimension_summary = None

    def load_dataset(self):
        """Load the processed product-level feedback dataset."""
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")

        self.df = pd.read_csv(DATA_PATH)

        if self.df.empty:
            raise ValueError("The processed feedback dataset is empty.")

        return self.df

    def load_embeddings(self):
        """Load the precomputed semantic embeddings."""
        if not EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(f"Embeddings not found: {EMBEDDINGS_PATH}")

        self.embeddings = np.load(EMBEDDINGS_PATH)

        if self.df is not None and len(self.embeddings) != len(self.df):
            raise ValueError(
                "Embedding count does not match the number of dataset records."
            )

        return self.embeddings

    def load_cluster_model(self):
        """Load the trained semantic clustering model."""
        if not CLUSTER_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Clustering model not found: {CLUSTER_MODEL_PATH}"
            )

        self.cluster_model = joblib.load(CLUSTER_MODEL_PATH)
        return self.cluster_model

    def load_genai_outputs(self):
        """Load saved GenAI experiment outputs."""
        if GENAI_OUTPUTS_PATH.exists():
            import json

            with open(GENAI_OUTPUTS_PATH, "r", encoding="utf-8") as file:
                self.genai_outputs = json.load(file)

        return self.genai_outputs

    def load_evaluation_artifacts(self):
        """Load saved GenAI evaluation results and summaries."""
        if EVALUATION_SCORES_PATH.exists():
            self.evaluation_scores = pd.read_csv(EVALUATION_SCORES_PATH)

        if EXPERIMENT_SUMMARY_PATH.exists():
            self.experiment_summary = pd.read_csv(EXPERIMENT_SUMMARY_PATH)

        if DIMENSION_SUMMARY_PATH.exists():
            self.dimension_summary = pd.read_csv(DIMENSION_SUMMARY_PATH)

        return {
            "scores": self.evaluation_scores,
            "experiments": self.experiment_summary,
            "dimensions": self.dimension_summary,
        }

    def load_all(self):
        """Load all available project data and artifacts."""
        self.load_dataset()
        self.load_embeddings()
        self.load_cluster_model()
        self.load_genai_outputs()
        self.load_evaluation_artifacts()

        return self

    def get_dataset(self):
        """Return the complete processed dataset."""
        if self.df is None:
            self.load_dataset()

        return self.df.copy()

    def get_summary(self):
        """Return high-level dataset and sentiment statistics."""
        if self.df is None:
            self.load_dataset()

        total_products = len(self.df)

        sentiment_counts = (
            self.df["sentiment"]
            .value_counts()
            .to_dict()
        )

        return {
            "total_products": total_products,
            "total_clusters": int(self.df["feedback_cluster"].nunique()),
            "positive_products": int(sentiment_counts.get("POSITIVE", 0)),
            "negative_products": int(sentiment_counts.get("NEGATIVE", 0)),
            "average_rating": round(float(self.df["rating"].mean()), 2),
            "positive_percentage": round(
                sentiment_counts.get("POSITIVE", 0) / total_products * 100, 2
            ),
            "negative_percentage": round(
                sentiment_counts.get("NEGATIVE", 0) / total_products * 100, 2
            ),
        }

    def get_cluster_summary(self):
        """Return product counts and sentiment distribution by cluster."""
        if self.df is None:
            self.load_dataset()

        cluster_summary = (
            self.df.groupby("cluster_label")
            .agg(
                product_count=("product_id", "nunique"),
                positive_count=(
                    "sentiment",
                    lambda values: (values == "POSITIVE").sum()
                ),
                negative_count=(
                    "sentiment",
                    lambda values: (values == "NEGATIVE").sum()
                ),
            )
            .reset_index()
        )

        cluster_summary["positive_percentage"] = (
            cluster_summary["positive_count"]
            / cluster_summary["product_count"] * 100
        ).round(2)

        cluster_summary["negative_percentage"] = (
            cluster_summary["negative_count"]
            / cluster_summary["product_count"] * 100
        ).round(2)

        return cluster_summary.sort_values(
            "negative_percentage",
            ascending=False
        ).reset_index(drop=True)

    def get_sentiment_distribution(self):
        """Return sentiment distribution for dashboard visualizations."""
        if self.df is None:
            self.load_dataset()

        return (
            self.df["sentiment"]
            .value_counts()
            .rename_axis("sentiment")
            .reset_index(name="count")
        )

    def get_rating_distribution(self):
        """Return product rating distribution."""
        if self.df is None:
            self.load_dataset()

        return (
            self.df["rating"]
            .value_counts()
            .sort_index()
            .rename_axis("rating")
            .reset_index(name="count")
        )

    def search_products(self, query="", sentiment=None, cluster=None):
        """Filter product records by name, sentiment, or cluster."""
        if self.df is None:
            self.load_dataset()

        results = self.df.copy()

        if query:
            results = results[
                results["product_name"].str.contains(
                    query,
                    case=False,
                    na=False
                )
            ]

        if sentiment:
            results = results[
                results["sentiment"] == sentiment
            ]

        if cluster is not None:
            results = results[
                results["cluster_label"] == cluster
            ]

        return results.reset_index(drop=True)
