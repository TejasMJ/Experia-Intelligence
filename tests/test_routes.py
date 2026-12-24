
def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200


def test_dashboard_page(client):
    response = client.get("/dashboard")
    assert response.status_code == 200


def test_insights_page(client):
    response = client.get("/insights")
    assert response.status_code == 200


def test_overview_api(client):
    response = client.get("/api/overview")

    assert response.status_code == 200
    assert response.is_json


def test_clusters_api(client):
    response = client.get("/api/clusters")

    assert response.status_code == 200
    assert response.is_json
    assert "clusters" in response.get_json()


def test_sentiment_api(client):
    response = client.get("/api/sentiment")

    assert response.status_code == 200
    assert response.is_json
    assert "sentiment" in response.get_json()


def test_products_api(client):
    response = client.get("/api/products")

    assert response.status_code == 200
    assert response.is_json

    data = response.get_json()

    assert "products" in data
    assert "total" in data
    assert isinstance(data["products"], list)


def test_product_search_api(client):
    response = client.get("/api/products?q=product")

    assert response.status_code == 200
    assert response.is_json


def test_evaluation_api(client):
    response = client.get("/api/evaluation")

    assert response.status_code in (200, 404)
    assert response.is_json


def test_missing_product_api(client):
    response = client.get(
        "/api/products/INVALID_PRODUCT_ID_12345"
    )

    assert response.status_code == 404


def test_product_insights_missing_product(client):
    response = client.post(
        "/api/ai/product-insights/INVALID_PRODUCT_ID_12345"
    )

    assert response.status_code == 404


def test_extraction_missing_product(client):
    response = client.post(
        "/api/ai/extract/INVALID_PRODUCT_ID_12345"
    )

    assert response.status_code == 404


def test_cluster_summary_missing_label(client):
    response = client.post(
        "/api/ai/cluster-summary",
        json={}
    )

    assert response.status_code == 400


def test_comparison_missing_product_ids(client):
    response = client.post(
        "/api/ai/compare",
        json={}
    )

    assert response.status_code == 400


def test_comparison_same_product_ids(client):
    response = client.post(
        "/api/ai/compare",
        json={
            "product_a_id": "PRODUCT_123",
            "product_b_id": "PRODUCT_123"
        }
    )

    assert response.status_code == 400
