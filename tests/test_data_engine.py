
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app.data_engine import DataEngine


@pytest.fixture
def engine():
    return DataEngine()


def test_load_dataset(engine):
    df = engine.load_dataset()

    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert len(df) == 1351

    required_columns = {
        "product_id",
        "product_name",
        "rating",
        "feedback_text",
        "sentiment",
        "feedback_cluster",
        "cluster_label",
    }

    assert required_columns.issubset(df.columns)


def test_product_ids_are_unique(engine):
    df = engine.load_dataset()

    assert df["product_id"].is_unique


def test_sentiment_labels(engine):
    df = engine.load_dataset()

    assert set(df["sentiment"].dropna().unique()).issubset(
        {"POSITIVE", "NEGATIVE"}
    )


def test_embeddings_exist(engine):
    embeddings = engine.load_embeddings()

    assert embeddings is not None
    assert embeddings.shape == (1351, 384)
    assert embeddings.dtype.name == "float32"


def test_embeddings_are_finite(engine):
    embeddings = engine.load_embeddings()

    assert embeddings is not None
    assert not pd.isna(embeddings).any()


def test_clustering_model_exists():
    project_root = Path(__file__).resolve().parents[1]

    model_path = (
        project_root
        / "artifacts"
        / "clustering"
        / "semantic_cluster_model.joblib"
    )

    assert model_path.exists()

    model = joblib.load(model_path)

    assert hasattr(model, "predict")
    assert model.n_clusters == 11


def test_genai_experiment_outputs_exist(engine):
    outputs = engine.load_genai_outputs()

    assert outputs is not None
    assert isinstance(outputs, (dict, list))


def test_genai_evaluation_artifacts_exist():
    project_root = Path(__file__).resolve().parents[1]
    artifacts_dir = project_root / "artifacts" / "genai"

    summary_path = artifacts_dir / "genai_experiment_summary.csv"
    scores_path = artifacts_dir / "genai_evaluation_scores.csv"
    dimensions_path = artifacts_dir / "genai_dimension_summary.csv"

    assert summary_path.exists()
    assert scores_path.exists()
    assert dimensions_path.exists()

    summary = pd.read_csv(summary_path)
    scores = pd.read_csv(scores_path)
    dimensions = pd.read_csv(dimensions_path)

    assert not summary.empty
    assert not scores.empty
    assert not dimensions.empty


def test_load_all(engine):
    result = engine.load_all()

    assert result is not None


def test_get_dataset_returns_copy(engine):
    original = engine.get_dataset()
    original = original.iloc[0:0]

    fresh = engine.get_dataset()

    assert not fresh.empty
    assert len(fresh) == 1351


def test_get_summary(engine):
    summary = engine.get_summary()

    assert summary["total_products"] == 1351
    assert summary["total_clusters"] == 11


def test_get_cluster_summary(engine):
    summary = engine.get_cluster_summary()

    assert isinstance(summary, pd.DataFrame)
    assert not summary.empty

    required_columns = {
        "cluster_label",
        "product_count",
        "positive_count",
        "negative_count",
    }

    assert required_columns.issubset(summary.columns)
    assert summary["product_count"].sum() == 1351


def test_get_sentiment_distribution(engine):
    distribution = engine.get_sentiment_distribution()

    assert isinstance(distribution, pd.DataFrame)
    assert not distribution.empty
    assert {"sentiment", "count"}.issubset(distribution.columns)
    assert distribution["count"].sum() == 1351


def test_get_rating_distribution(engine):
    distribution = engine.get_rating_distribution()

    assert isinstance(distribution, pd.DataFrame)
    assert {"rating", "count"}.issubset(distribution.columns)

    expected_count = engine.get_dataset()["rating"].notna().sum()

    assert distribution["count"].sum() == expected_count


def test_search_products(engine):
    results = engine.search_products("Philips")

    assert isinstance(results, pd.DataFrame)
    assert not results.empty

    assert results["product_name"].str.contains(
        "Philips",
        case=False,
        na=False,
    ).any()
