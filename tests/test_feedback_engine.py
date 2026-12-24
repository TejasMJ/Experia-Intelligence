
import pandas as pd
import pytest

from app.feedback_engine import FeedbackEngine


@pytest.fixture
def engine():
    return FeedbackEngine()


def test_feedback_engine_initialization(engine):
    assert engine.df is not None
    assert len(engine.df) == 1351


def test_get_feedback_overview(engine):
    overview = engine.get_feedback_overview()

    assert overview["total_products"] == 1351
    assert overview["positive_products"] == 869
    assert overview["negative_products"] == 482
    assert overview["positive_percentage"] == 64.32
    assert overview["negative_percentage"] == 35.68
    assert isinstance(overview["average_rating"], float)


def test_get_cluster_insights(engine):
    clusters = engine.get_cluster_insights()

    assert isinstance(clusters, pd.DataFrame)
    assert len(clusters) == 11
    assert "cluster_label" in clusters.columns
    assert "negative_percentage" in clusters.columns


def test_get_priority_clusters(engine):
    clusters = engine.get_priority_clusters(limit=5)

    assert len(clusters) == 5
    assert clusters["negative_percentage"].is_monotonic_decreasing


def test_get_priority_clusters_custom_limit(engine):
    clusters = engine.get_priority_clusters(limit=3)

    assert len(clusters) == 3


def test_get_sentiment_by_cluster(engine):
    result = engine.get_sentiment_by_cluster()

    assert isinstance(result, pd.DataFrame)
    assert "cluster_label" in result.columns
    assert "POSITIVE" in result.columns
    assert "NEGATIVE" in result.columns


def test_get_product_feedback(engine):
    product_id = engine.df.iloc[0]["product_id"]

    product = engine.get_product_feedback(product_id)

    assert product is not None
    assert str(product["product_id"]) == str(product_id)


def test_get_product_feedback_missing(engine):
    product = engine.get_product_feedback(
        "INVALID_PRODUCT_ID_12345"
    )

    assert product is None


def test_get_negative_products(engine):
    products = engine.get_negative_products(limit=10)

    assert len(products) == 10
    assert (products["sentiment"] == "NEGATIVE").all()


def test_get_positive_products(engine):
    products = engine.get_positive_products(limit=10)

    assert len(products) == 10
    assert (products["sentiment"] == "POSITIVE").all()


def test_search_feedback_by_product_name(engine):
    results = engine.search_feedback(query="Philips")

    assert isinstance(results, pd.DataFrame)
    assert not results.empty
    assert results.astype(str).apply(
        lambda column: column.str.contains(
            "Philips", case=False, na=False
        ).any()
    ).any()


def test_search_feedback_by_sentiment(engine):
    results = engine.search_feedback(sentiment="NEGATIVE")

    assert not results.empty
    assert (results["sentiment"] == "NEGATIVE").all()


def test_search_feedback_by_cluster(engine):
    results = engine.search_feedback(
        cluster="Charging Accessories"
    )

    assert not results.empty
    assert (
        results["cluster_label"] == "Charging Accessories"
    ).all()


def test_search_feedback_combined_filters(engine):
    results = engine.search_feedback(
        sentiment="POSITIVE",
        cluster="Charging Accessories",
    )

    if not results.empty:
        assert (results["sentiment"] == "POSITIVE").all()
        assert (
            results["cluster_label"] == "Charging Accessories"
        ).all()


def test_search_feedback_no_matches(engine):
    results = engine.search_feedback(
        query="NONEXISTENT_PRODUCT_XYZ"
    )

    assert results.empty


def test_get_cluster_feedback_samples(engine):
    samples = engine.get_cluster_feedback_samples(
        "Charging Accessories",
        limit=5,
    )

    assert isinstance(samples, pd.DataFrame)
    assert len(samples) == 5

    expected_columns = {
        "product_id",
        "product_name",
        "rating",
        "sentiment",
        "feedback_text",
    }

    assert expected_columns.issubset(samples.columns)


def test_get_cluster_feedback_samples_missing_cluster(engine):
    samples = engine.get_cluster_feedback_samples(
        "NONEXISTENT_CLUSTER"
    )

    assert isinstance(samples, pd.DataFrame)
    assert samples.empty


def test_get_cluster_feedback_samples_custom_limit(engine):
    samples = engine.get_cluster_feedback_samples(
        "Charging Accessories",
        limit=3,
    )

    assert len(samples) == 3
