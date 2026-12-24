
import pandas as pd

from app.data_engine import DataEngine


class FeedbackEngine:
    """Generate customer feedback intelligence from processed product data."""

    def __init__(self, data_engine=None):
        self.data_engine = data_engine or DataEngine()
        self.df = self.data_engine.get_dataset()

    def get_feedback_overview(self):
        """Return overall feedback and sentiment metrics."""
        total = len(self.df)

        sentiment_counts = self.df["sentiment"].value_counts()

        return {
            "total_products": total,
            "positive_products": int(sentiment_counts.get("POSITIVE", 0)),
            "negative_products": int(sentiment_counts.get("NEGATIVE", 0)),
            "positive_percentage": round(
                sentiment_counts.get("POSITIVE", 0) / total * 100, 2
            ),
            "negative_percentage": round(
                sentiment_counts.get("NEGATIVE", 0) / total * 100, 2
            ),
            "average_rating": round(float(self.df["rating"].mean()), 2),
        }

    def get_cluster_insights(self):
        """Return cluster-level sentiment and feedback statistics."""
        return self.data_engine.get_cluster_summary()

    def get_priority_clusters(self, limit=5):
        """Identify clusters with the highest negative sentiment."""
        clusters = self.get_cluster_insights()

        return (
            clusters.sort_values(
                ["negative_percentage", "product_count"],
                ascending=[False, False]
            )
            .head(limit)
            .reset_index(drop=True)
        )

    def get_sentiment_by_cluster(self):
        """Return sentiment counts grouped by cluster."""
        return (
            self.df.groupby(
                ["cluster_label", "sentiment"]
            )
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )

    def get_product_feedback(self, product_id):
        """Retrieve feedback information for a specific product."""
        result = self.df[
            self.df["product_id"].astype(str) == str(product_id)
        ]

        if result.empty:
            return None

        return result.iloc[0].to_dict()

    def get_negative_products(self, limit=20):
        """Retrieve products with negative sentiment predictions."""
        results = self.df[
            self.df["sentiment"] == "NEGATIVE"
        ].copy()

        sort_column = (
            "sentiment_confidence"
            if "sentiment_confidence" in results.columns
            else "rating"
        )

        ascending = sort_column == "sentiment_confidence"

        return (
            results.sort_values(sort_column, ascending=ascending)
            .head(limit)
            .reset_index(drop=True)
        )

    def get_positive_products(self, limit=20):
        """Retrieve products with positive sentiment predictions."""
        results = self.df[
            self.df["sentiment"] == "POSITIVE"
        ].copy()

        sort_column = (
            "sentiment_confidence"
            if "sentiment_confidence" in results.columns
            else "rating"
        )

        return (
            results.sort_values(sort_column, ascending=False)
            .head(limit)
            .reset_index(drop=True)
        )

    def search_feedback(self, query="", sentiment=None, cluster=None):
        """Search product feedback using text and optional filters."""
        results = self.df.copy()

        if query:
            searchable_columns = [
                column
                for column in [
                    "product_name",
                    "feedback_text",
                    "review_title_clean",
                    "review_content_clean",
                ]
                if column in results.columns
            ]

            if searchable_columns:
                mask = pd.Series(False, index=results.index)

                for column in searchable_columns:
                    mask |= results[column].astype(str).str.contains(
                        query,
                        case=False,
                        na=False
                    )

                results = results[mask]

        if sentiment:
            results = results[
                results["sentiment"] == sentiment
            ]

        if cluster:
            results = results[
                results["cluster_label"] == cluster
            ]

        return results.reset_index(drop=True)

    def get_cluster_feedback_samples(self, cluster_label, limit=5):
        """Retrieve representative product feedback from a cluster."""
        results = self.df[
            self.df["cluster_label"] == cluster_label
        ].copy()

        if results.empty:
            return results

        if "sentiment_confidence" in results.columns:
            results = results.sort_values(
                "sentiment_confidence",
                ascending=False
            )

        columns = [
            column
            for column in [
                "product_id",
                "product_name",
                "rating",
                "sentiment",
                "feedback_text",
            ]
            if column in results.columns
        ]

        return results[columns].head(limit).reset_index(drop=True)
