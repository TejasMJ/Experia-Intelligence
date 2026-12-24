
import math
import bleach
import markdown

import numpy as np
import pandas as pd

from flask import Blueprint, current_app, jsonify, render_template, request

from app.feedback_engine import FeedbackEngine
from app.ai_engine import AIEngine


main = Blueprint("main", __name__)

feedback_engine = None
ai_engine = None


# ---------------------------------------------------------
# Engine Initialization
# ---------------------------------------------------------

def get_feedback_engine():
    global feedback_engine

    if feedback_engine is None:
        feedback_engine = FeedbackEngine()

    return feedback_engine


def get_ai_engine():
    global ai_engine

    if ai_engine is None:
        ai_engine = AIEngine()

    return ai_engine


# ---------------------------------------------------------
# Markdown Rendering and Sanitization
# ---------------------------------------------------------

ALLOWED_TAGS = [
    "h1", "h2", "h3", "h4",
    "p", "br", "hr",
    "strong", "b", "em", "i",
    "ul", "ol", "li",
    "blockquote",
    "table", "thead", "tbody", "tr", "th", "td",
    "code", "pre",
    "a",
]


ALLOWED_ATTRIBUTES = {
    "a": ["href", "title"],
}


def render_safe_markdown(content):
    """Convert Markdown into sanitized HTML."""

    if not isinstance(content, str):
        return ""

    rendered_html = markdown.markdown(
        content,
        extensions=[
            "tables",
            "fenced_code",
            "sane_lists",
        ],
    )

    return bleach.clean(
        rendered_html,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        protocols=["http", "https", "mailto"],
        strip=True,
    )


# ---------------------------------------------------------
# JSON Serialization Helpers
# ---------------------------------------------------------

def sanitize_records(value):
    if isinstance(value, dict):
        return {
            key: sanitize_records(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [sanitize_records(item) for item in value]

    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None

    return value


def safe_json(data, status=200):
    return jsonify(sanitize_records(data)), status


# ---------------------------------------------------------
# Page Routes
# ---------------------------------------------------------

@main.route("/")
def index():
    return render_template("index.html")


@main.route("/dashboard")
def dashboard():
    engine = get_feedback_engine()

    return render_template(
        "dashboard.html",
        overview=sanitize_records(engine.get_feedback_overview()),
        clusters=sanitize_records(
            engine.get_cluster_insights().to_dict(orient="records")
        ),
        sentiment=sanitize_records(
            engine.data_engine.get_sentiment_distribution().to_dict(
                orient="records"
            )
        ),
    )


@main.route("/insights")
def insights():
    engine = get_feedback_engine()

    evaluation = engine.data_engine.experiment_summary

    if evaluation is not None:
        evaluation = sanitize_records(
            evaluation.to_dict(orient="records")
        )
    else:
        evaluation = []

    return render_template(
        "insights.html",
        overview=sanitize_records(engine.get_feedback_overview()),
        clusters=sanitize_records(
            engine.get_cluster_insights().to_dict(orient="records")
        ),
        priority_clusters=sanitize_records(
            engine.get_priority_clusters().to_dict(orient="records")
        ),
        evaluation=evaluation,
    )


# ---------------------------------------------------------
# Dashboard API Routes
# ---------------------------------------------------------

@main.route("/api/overview")
def api_overview():
    result = get_feedback_engine().get_feedback_overview()
    return safe_json(result)


@main.route("/api/clusters")
def api_clusters():
    clusters = get_feedback_engine().get_cluster_insights()

    return safe_json({
        "clusters": clusters.to_dict(orient="records")
    })


@main.route("/api/sentiment")
def api_sentiment():
    sentiment = get_feedback_engine().data_engine.get_sentiment_distribution()

    return safe_json({
        "sentiment": sentiment.to_dict(orient="records")
    })


@main.route("/api/products")
def api_products():
    engine = get_feedback_engine()

    query = request.args.get("q", "").strip()
    sentiment = request.args.get("sentiment") or None
    cluster = request.args.get("cluster") or None

    results = engine.search_feedback(
        query=query,
        sentiment=sentiment,
        cluster=cluster,
    )

    records = results.to_dict(orient="records")

    return safe_json({
        "products": records,
        "total": len(records),
    })


@main.route("/api/products/<product_id>")
def api_product_detail(product_id):
    product = get_feedback_engine().get_product_feedback(product_id)

    if product is None:
        return safe_json({
            "error": "Product not found."
        }, 404)

    return safe_json({
        "product": product
    })


@main.route("/api/cluster/<path:cluster_label>/samples")
def api_cluster_samples(cluster_label):
    engine = get_feedback_engine()
    samples = engine.get_cluster_feedback_samples(cluster_label)

    return safe_json({
        "samples": samples.to_dict(orient="records")
    })


# ---------------------------------------------------------
# GenAI API Routes
# ---------------------------------------------------------

@main.route("/api/ai/product-insights/<product_id>", methods=["POST"])
def api_product_insights(product_id):
    engine = get_feedback_engine()
    product = engine.get_product_feedback(product_id)

    if product is None:
        return safe_json({
            "error": "Product not found."
        }, 404)

    try:
        result = get_ai_engine().generate_product_insights(product)

        return safe_json({
            "insights": result,
            "insights_html": render_safe_markdown(result),
        })

    except Exception:
        current_app.logger.exception(
            "Product insight generation failed."
        )

        return safe_json({
            "error": "Unable to generate product insights."
        }, 502)


@main.route("/api/ai/cluster-summary", methods=["POST"])
def api_cluster_summary():
    engine = get_feedback_engine()
    payload = request.get_json(silent=True) or {}

    cluster_label = payload.get("cluster_label", "").strip()
    limit = payload.get("limit", 5)

    if not cluster_label:
        return safe_json({
            "error": "Cluster label is required."
        }, 400)

    try:
        limit = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        return safe_json({
            "error": "Invalid sample limit."
        }, 400)

    samples = engine.get_cluster_feedback_samples(
        cluster_label,
        limit=limit,
    )

    if samples.empty:
        return safe_json({
            "error": "Cluster not found."
        }, 404)

    try:
        result = get_ai_engine().generate_cluster_summary(
            cluster_label,
            samples,
        )

        return safe_json({
            "summary": result,
            "summary_html": render_safe_markdown(result),
        })

    except Exception:
        current_app.logger.exception(
            "Cluster summary generation failed."
        )

        return safe_json({
            "error": "Unable to generate cluster summary."
        }, 502)


@main.route("/api/ai/extract/<product_id>", methods=["POST"])
def api_extract_feedback(product_id):
    engine = get_feedback_engine()
    product = engine.get_product_feedback(product_id)

    if product is None:
        return safe_json({
            "error": "Product not found."
        }, 404)

    try:
        result = get_ai_engine().extract_feedback(product)

        return safe_json({
            "extraction": result
        })

    except Exception:
        current_app.logger.exception(
            "Feedback extraction failed."
        )

        return safe_json({
            "error": "Unable to extract feedback."
        }, 502)


@main.route("/api/ai/compare", methods=["POST"])
def api_compare_products():
    payload = request.get_json(silent=True) or {}

    product_a_id = payload.get("product_a_id")
    product_b_id = payload.get("product_b_id")

    if not product_a_id or not product_b_id:
        return safe_json({
            "error": "Both product IDs are required."
        }, 400)

    if product_a_id == product_b_id:
        return safe_json({
            "error": "Select two different products."
        }, 400)

    engine = get_feedback_engine()

    product_a = engine.get_product_feedback(product_a_id)
    product_b = engine.get_product_feedback(product_b_id)

    if product_a is None or product_b is None:
        return safe_json({
            "error": "One or both products were not found."
        }, 404)

    try:
        result = get_ai_engine().generate_comparative_analysis(
            product_a,
            product_b,
        )

        return safe_json({
            "comparison": result,
            "comparison_html": render_safe_markdown(result),
        })

    except Exception:
        current_app.logger.exception(
            "Comparative analysis failed."
        )

        return safe_json({
            "error": "Unable to generate comparative analysis."
        }, 502)


@main.route("/api/ai/business-recommendations", methods=["POST"])
def api_business_recommendations():
    engine = get_feedback_engine()

    try:
        result = get_ai_engine().generate_business_recommendations(
            engine.get_cluster_insights()
        )

        return safe_json({
            "recommendations": result,
            "recommendations_html": render_safe_markdown(result),
        })

    except Exception:
        current_app.logger.exception(
            "Business recommendation generation failed."
        )

        return safe_json({
            "error": "Unable to generate business recommendations."
        }, 502)


# ---------------------------------------------------------
# GenAI Evaluation API
# ---------------------------------------------------------

@main.route("/api/evaluation")
def api_evaluation():
    data_engine = get_feedback_engine().data_engine
    summary = data_engine.experiment_summary

    if summary is None:
        return safe_json({
            "error": "Evaluation summary is unavailable."
        }, 404)

    return safe_json({
        "evaluation": summary.to_dict(orient="records")
    })
