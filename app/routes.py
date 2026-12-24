
from flask import Blueprint, current_app, jsonify, render_template, request

from app.feedback_engine import FeedbackEngine
from app.ai_engine import AIEngine


main = Blueprint("main", __name__)

feedback_engine = None
ai_engine = None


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
        overview=engine.get_feedback_overview(),
        clusters=engine.get_cluster_insights().to_dict(orient="records"),
        sentiment=engine.data_engine.get_sentiment_distribution().to_dict(
            orient="records"
        ),
    )


@main.route("/insights")
def insights():
    engine = get_feedback_engine()

    evaluation = engine.data_engine.experiment_summary

    if evaluation is not None:
        evaluation = evaluation.to_dict(orient="records")
    else:
        evaluation = []

    return render_template(
        "insights.html",
        overview=engine.get_feedback_overview(),
        clusters=engine.get_cluster_insights().to_dict(orient="records"),
        priority_clusters=engine.get_priority_clusters().to_dict(
            orient="records"
        ),
        evaluation=evaluation,
    )


# ---------------------------------------------------------
# Dashboard API Routes
# ---------------------------------------------------------

@main.route("/api/overview")
def api_overview():
    return jsonify(get_feedback_engine().get_feedback_overview())


@main.route("/api/clusters")
def api_clusters():
    clusters = get_feedback_engine().get_cluster_insights()

    return jsonify({
        "clusters": clusters.to_dict(orient="records")
    })


@main.route("/api/sentiment")
def api_sentiment():
    sentiment = get_feedback_engine().data_engine.get_sentiment_distribution()

    return jsonify({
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

    return jsonify({
        "products": records,
        "total": len(records),
    })


@main.route("/api/products/<product_id>")
def api_product_detail(product_id):
    product = get_feedback_engine().get_product_feedback(product_id)

    if product is None:
        return jsonify({"error": "Product not found."}), 404

    return jsonify({"product": product})


@main.route("/api/cluster/<path:cluster_label>/samples")
def api_cluster_samples(cluster_label):
    engine = get_feedback_engine()
    samples = engine.get_cluster_feedback_samples(cluster_label)

    return jsonify({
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
        return jsonify({"error": "Product not found."}), 404

    try:
        result = get_ai_engine().generate_product_insights(product)

        return jsonify({
            "insights": result
        })

    except Exception:
        current_app.logger.exception(
            "Product insight generation failed."
        )

        return jsonify({
            "error": "Unable to generate product insights."
        }), 502


@main.route("/api/ai/cluster-summary", methods=["POST"])
def api_cluster_summary():
    engine = get_feedback_engine()
    payload = request.get_json(silent=True) or {}

    cluster_label = payload.get("cluster_label", "").strip()
    limit = payload.get("limit", 5)

    if not cluster_label:
        return jsonify({
            "error": "Cluster label is required."
        }), 400

    try:
        limit = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        return jsonify({
            "error": "Invalid sample limit."
        }), 400

    samples = engine.get_cluster_feedback_samples(
        cluster_label,
        limit=limit,
    )

    if samples.empty:
        return jsonify({
            "error": "Cluster not found."
        }), 404

    try:
        result = get_ai_engine().generate_cluster_summary(
            cluster_label,
            samples,
        )

        return jsonify({
            "summary": result
        })

    except Exception:
        current_app.logger.exception(
            "Cluster summary generation failed."
        )

        return jsonify({
            "error": "Unable to generate cluster summary."
        }), 502


@main.route("/api/ai/extract/<product_id>", methods=["POST"])
def api_extract_feedback(product_id):
    engine = get_feedback_engine()
    product = engine.get_product_feedback(product_id)

    if product is None:
        return jsonify({
            "error": "Product not found."
        }), 404

    try:
        result = get_ai_engine().extract_feedback(product)

        return jsonify({
            "extraction": result
        })

    except Exception:
        current_app.logger.exception(
            "Feedback extraction failed."
        )

        return jsonify({
            "error": "Unable to extract feedback."
        }), 502


@main.route("/api/ai/compare", methods=["POST"])
def api_compare_products():
    payload = request.get_json(silent=True) or {}

    product_a_id = payload.get("product_a_id")
    product_b_id = payload.get("product_b_id")

    if not product_a_id or not product_b_id:
        return jsonify({
            "error": "Both product IDs are required."
        }), 400

    engine = get_feedback_engine()

    product_a = engine.get_product_feedback(product_a_id)
    product_b = engine.get_product_feedback(product_b_id)

    if product_a is None or product_b is None:
        return jsonify({
            "error": "One or both products were not found."
        }), 404

    try:
        result = get_ai_engine().generate_comparative_analysis(
            product_a,
            product_b,
        )

        return jsonify({
            "comparison": result
        })

    except Exception:
        current_app.logger.exception(
            "Comparative analysis failed."
        )

        return jsonify({
            "error": "Unable to generate comparative analysis."
        }), 502


@main.route("/api/ai/business-recommendations", methods=["POST"])
def api_business_recommendations():
    engine = get_feedback_engine()

    try:
        result = get_ai_engine().generate_business_recommendations(
            engine.get_cluster_insights()
        )

        return jsonify({
            "recommendations": result
        })

    except Exception:
        current_app.logger.exception(
            "Business recommendation generation failed."
        )

        return jsonify({
            "error": "Unable to generate business recommendations."
        }), 502


# ---------------------------------------------------------
# GenAI Evaluation API
# ---------------------------------------------------------

@main.route("/api/evaluation")
def api_evaluation():
    data_engine = get_feedback_engine().data_engine
    summary = data_engine.experiment_summary

    if summary is None:
        return jsonify({
            "error": "Evaluation summary is unavailable."
        }), 404

    return jsonify({
        "evaluation": summary.to_dict(orient="records")
    })
