
import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.ai_engine import AIEngine


@pytest.fixture
def engine():
    with patch("app.ai_engine.Groq") as mock_groq:
        instance = AIEngine()
        instance.client = mock_groq.return_value
        yield instance


@pytest.fixture
def sample_product():
    return {
        "product_id": "TEST001",
        "product_name": "Test Product",
        "rating": 4.0,
        "sentiment": "POSITIVE",
        "feedback_text": "Good quality and reliable performance.",
    }


def mock_response(content):
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def test_ai_engine_initialization(engine):
    assert engine.model == "openai/gpt-oss-20b"
    assert engine.client is not None


def test_missing_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with patch("app.ai_engine.Groq"):
            with pytest.raises(ValueError, match="GROQ_API_KEY"):
                AIEngine()


def test_generate_response(engine):
    engine.client.chat.completions.create.return_value = (
        mock_response("Test AI response")
    )

    result = engine._generate("System prompt", "User prompt")

    assert result == "Test AI response"
    engine.client.chat.completions.create.assert_called_once()


def test_generate_product_insights(engine, sample_product):
    engine.client.chat.completions.create.return_value = (
        mock_response("Product feedback analysis")
    )

    result = engine.generate_product_insights(sample_product)

    assert result == "Product feedback analysis"


def test_generate_cluster_summary(engine):
    products = pd.DataFrame([
        {
            "product_name": "Product A",
            "rating": 4.0,
            "sentiment": "POSITIVE",
            "feedback_text": "Good quality.",
        },
        {
            "product_name": "Product B",
            "rating": 2.0,
            "sentiment": "NEGATIVE",
            "feedback_text": "Poor durability.",
        },
    ])

    engine.client.chat.completions.create.return_value = (
        mock_response("Cluster analysis")
    )

    result = engine.generate_cluster_summary(
        "Charging Accessories",
        products,
    )

    assert result == "Cluster analysis"


def test_extract_feedback_valid_json(engine, sample_product):
    expected = {
        "positive_themes": ["Good quality"],
        "negative_themes": [],
        "customer_complaints": [],
        "improvement_opportunities": [],
        "evidence_limitations": [],
    }

    engine.client.chat.completions.create.return_value = (
        mock_response(json.dumps(expected))
    )

    result = engine.extract_feedback(sample_product)

    assert result == expected


def test_parse_json_with_markdown_fences(engine):
    response = '```json\n{"positive_themes": ["Quality"]}\n```'

    result = engine._parse_json(response)

    assert result == {
        "positive_themes": ["Quality"]
    }


def test_parse_json_invalid_response(engine):
    response = "This is not valid JSON."

    result = engine._parse_json(response)

    assert "error" in result
    assert result["raw_response"] == response


def test_generate_comparative_analysis(engine, sample_product):
    product_b = {
        **sample_product,
        "product_id": "TEST002",
        "product_name": "Another Test Product",
    }

    engine.client.chat.completions.create.return_value = (
        mock_response("Comparative analysis")
    )

    result = engine.generate_comparative_analysis(
        sample_product,
        product_b,
    )

    assert result == "Comparative analysis"


def test_generate_business_recommendations(engine):
    cluster_summary = pd.DataFrame([
        {
            "cluster_label": "Charging Accessories",
            "product_count": 200,
            "positive_count": 149,
            "negative_count": 51,
            "positive_percentage": 74.5,
            "negative_percentage": 25.5,
        }
    ])

    engine.client.chat.completions.create.return_value = (
        mock_response("Business recommendations")
    )

    result = engine.generate_business_recommendations(
        cluster_summary
    )

    assert result == "Business recommendations"


def test_generate_uses_configured_model(engine):
    engine.client.chat.completions.create.return_value = (
        mock_response("Response")
    )

    engine._generate("System", "User")

    kwargs = engine.client.chat.completions.create.call_args.kwargs

    assert kwargs["model"] == "openai/gpt-oss-20b"
    assert kwargs["temperature"] == 0.2
    assert kwargs["reasoning_effort"] == "low"
