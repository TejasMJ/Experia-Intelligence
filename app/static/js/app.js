
document.addEventListener("DOMContentLoaded", () => {
    const data = window.EXPERIA_DATA || {};
    const overview = data.overview || {};
    const clusters = data.clusters || [];
    const sentiment = data.sentiment || {};

    const COLORS = {
        accent: "#9a8cff",
        green: "#58c9a5",
        red: "#f17f91",
        blue: "#77aef7",
        text: "#a0aabb",
        grid: "rgba(255,255,255,0.07)",
        background: "transparent"
    };

    const chartConfig = {
        responsive: true,
        displayModeBar: false
    };

    const chartLayout = {
        paper_bgcolor: COLORS.background,
        plot_bgcolor: COLORS.background,
        font: {
            family: "DM Sans, sans-serif",
            color: COLORS.text,
            size: 10
        },
        margin: { l: 35, r: 20, t: 15, b: 35 },
        showlegend: true,
        legend: {
            orientation: "h",
            x: 0,
            y: -0.18,
            font: { size: 10 }
        }
    };

    function showLoading(element) {
        element.innerHTML = `
            <div class="loading-state">
                <span class="loading-spinner"></span>
                Processing intelligence...
            </div>
        `;
    }

    function showError(element, message) {
        element.innerHTML = `
            <div class="error-message">${escapeHTML(message)}</div>
        `;
    }

    function escapeHTML(value) {
        return String(value ?? "").replace(/[&<>"']/g, char => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        })[char]);
    }

    function formatNumber(value) {
        return Number(value || 0).toLocaleString("en-IN");
    }

    function formatPercentage(value) {
        return `${Number(value || 0).toFixed(2)}%`;
    }

    async function fetchJSON(url, options = {}) {
        const response = await fetch(url, {
            headers: {
                "Content-Type": "application/json",
                ...(options.headers || {})
            },
            ...options
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || result.message || "Request failed.");
        }

        return result;
    }

    function renderSentimentChart() {
        const element = document.getElementById("sentimentChart");
        if (!element) return;

        const positive = Number(sentiment.positive || 869);
        const negative = Number(sentiment.negative || 482);

        Plotly.newPlot(element, [{
            type: "pie",
            labels: ["Positive", "Negative"],
            values: [positive, negative],
            hole: 0.72,
            marker: {
                colors: [COLORS.green, COLORS.red],
                line: { color: "#151c27", width: 4 }
            },
            textinfo: "none",
            hovertemplate: "%{label}: %{value} products (%{percent})<extra></extra>"
        }], {
            ...chartLayout,
            margin: { l: 15, r: 15, t: 10, b: 35 },
            annotations: [{
                text: `${((positive / (positive + negative || 1)) * 100).toFixed(1)}%<br><span style="font-size:10px;color:#a0aabb">Positive</span>`,
                showarrow: false,
                font: {
                    size: 22,
                    color: "#edf1f7",
                    family: "Manrope, sans-serif"
                }
            }],
            legend: {
                orientation: "h",
                x: 0.5,
                xanchor: "center",
                y: -0.12
            }
        }, chartConfig);
    }

    function renderRatingChart() {
        const element = document.getElementById("ratingChart");
        if (!element) return;

        const distribution = data.rating || {};
        const labels = Object.keys(distribution).sort((a, b) => Number(a) - Number(b));
        const values = labels.map(key => Number(distribution[key] || 0));

        if (!labels.length) {
            element.innerHTML = `<div class="empty-state">Rating distribution unavailable.</div>`;
            return;
        }

        Plotly.newPlot(element, [{
            type: "bar",
            x: labels,
            y: values,
            marker: {
                color: COLORS.accent,
                opacity: 0.85,
                line: { width: 0 }
            },
            hovertemplate: "Rating %{x}: %{y} products<extra></extra>"
        }], {
            ...chartLayout,
            showlegend: false,
            xaxis: {
                title: "Product rating",
                gridcolor: COLORS.grid,
                zeroline: false
            },
            yaxis: {
                title: "Products",
                gridcolor: COLORS.grid,
                zeroline: false
            }
        }, chartConfig);
    }

    function renderClusterChart() {
        const element = document.getElementById("clusterChart");
        if (!element) return;

        if (!clusters.length) {
            element.innerHTML = `<div class="empty-state">Cluster information unavailable.</div>`;
            return;
        }

        const sorted = [...clusters].sort(
            (a, b) => Number(b.product_count) - Number(a.product_count)
        );

        Plotly.newPlot(element, [
            {
                type: "bar",
                orientation: "h",
                y: sorted.map(item => item.cluster_label),
                x: sorted.map(item => Number(item.positive_count || 0)),
                name: "Positive",
                marker: { color: COLORS.green },
                hovertemplate: "%{y}<br>Positive: %{x}<extra></extra>"
            },
            {
                type: "bar",
                orientation: "h",
                y: sorted.map(item => item.cluster_label),
                x: sorted.map(item => Number(item.negative_count || 0)),
                name: "Negative",
                marker: { color: COLORS.red },
                hovertemplate: "%{y}<br>Negative: %{x}<extra></extra>"
            }
        ], {
            ...chartLayout,
            barmode: "stack",
            height: Math.max(300, sorted.length * 43),
            margin: { l: 190, r: 20, t: 15, b: 35 },
            xaxis: {
                title: "Number of products",
                gridcolor: COLORS.grid,
                zeroline: false
            },
            yaxis: {
                autorange: "reversed",
                automargin: true,
                gridcolor: COLORS.grid
            }
        }, chartConfig);
    }

    function renderCharts() {
        if (typeof Plotly === "undefined") return;

        renderSentimentChart();
        renderRatingChart();
        renderClusterChart();
    }

    // -----------------------------------------------------
    // Product explorer
    // -----------------------------------------------------

    let currentPage = 1;
    const pageSize = 15;
    let currentSearch = "";
    let currentSentiment = "";
    let currentCluster = "";
    let isLoadingProducts = false;

    async function loadProducts(reset = true) {
        const tbody = document.getElementById("productTableBody");
        if (!tbody || isLoadingProducts) return;

        if (reset) {
            currentPage = 1;
            tbody.innerHTML = `
                <tr><td colspan="6" class="empty-state">Loading products...</td></tr>
            `;
        }

        isLoadingProducts = true;

        try {
            const params = new URLSearchParams({
                q: currentSearch,
                sentiment: currentSentiment,
                cluster: currentCluster,
                page: currentPage,
                per_page: pageSize
            });

            const result = await fetchJSON(`/api/products?${params}`);
            const products = result.products || result.data || [];

            if (reset) tbody.innerHTML = "";

            if (!products.length && reset) {
                tbody.innerHTML = `
                    <tr><td colspan="6" class="empty-state">No matching products found.</td></tr>
                `;
            } else {
                products.forEach(product => {
                    const sentimentClass =
                        String(product.sentiment).toUpperCase() === "POSITIVE"
                            ? "positive-text"
                            : "negative-text";

                    const confidence = product.sentiment_confidence == null
                        ? "N/A"
                        : `${(Number(product.sentiment_confidence) * 100).toFixed(1)}%`;

                    const row = document.createElement("tr");

                    row.innerHTML = `
                        <td class="table-primary">${escapeHTML(product.product_name)}</td>
                        <td>${escapeHTML(product.rating ?? "N/A")}</td>
                        <td class="${sentimentClass}">
                            ${escapeHTML(product.sentiment || "N/A")}
                        </td>
                        <td>${escapeHTML(confidence)}</td>
                        <td>${escapeHTML(product.cluster_label || "Unassigned")}</td>
                        <td>
                            <button class="text-link view-product"
                                data-product-id="${escapeHTML(product.product_id)}">
                                View →
                            </button>
                        </td>
                    `;

                    tbody.appendChild(row);
                });
            }

            const total = Number(result.total ?? result.total_count ?? products.length);
            const countElement = document.getElementById("productResultCount");

            if (countElement) {
                countElement.textContent = `${formatNumber(total)} matching products`;
            }

            const loadMore = document.getElementById("loadMoreProducts");
            if (loadMore) {
                loadMore.style.display =
                    products.length < pageSize || currentPage * pageSize >= total
                        ? "none"
                        : "inline-block";
            }

        } catch (error) {
            if (reset) {
                showError(tbody, error.message);
            }
        } finally {
            isLoadingProducts = false;
        }
    }

    const searchButton = document.getElementById("searchProducts");

    if (searchButton) {
        searchButton.addEventListener("click", () => {
            currentSearch = document.getElementById("productSearch").value.trim();
            currentSentiment = document.getElementById("sentimentFilter").value;
            currentCluster = document.getElementById("clusterFilter").value;
            loadProducts(true);
        });
    }

    const searchInput = document.getElementById("productSearch");

    if (searchInput) {
        searchInput.addEventListener("keydown", event => {
            if (event.key === "Enter") {
                searchButton?.click();
            }
        });
    }

    const loadMoreButton = document.getElementById("loadMoreProducts");

    if (loadMoreButton) {
        loadMoreButton.addEventListener("click", () => {
            currentPage += 1;
            loadProducts(false);
        });
    }

    const productTable = document.getElementById("productTableBody");

    if (productTable) {
        productTable.addEventListener("click", event => {
            const button = event.target.closest(".view-product");
            if (!button) return;

            const productId = button.dataset.productId;
            const input = document.getElementById("productInsightId");

            if (input) {
                input.value = productId;
                input.scrollIntoView({ behavior: "smooth", block: "center" });
            }
        });
    }

    // -----------------------------------------------------
    // AI output rendering
    // -----------------------------------------------------

    const outputElement = document.getElementById("aiOutput");
    const outputStatus = document.getElementById("outputStatus");

    function renderAIOutput(result) {
        if (!outputElement) return;

        const htmlContent =
            result.insights_html ??
            result.summary_html ??
            result.comparison_html ??
            result.recommendations_html;

        if (typeof htmlContent === "string" && htmlContent.trim()) {
            outputElement.innerHTML = `
                <div class="ai-result ai-markdown">
                    ${htmlContent}
                </div>
            `;
        } else {
            const content =
                result.result ??
                result.analysis ??
                result.insights ??
                result.summary ??
                result.recommendations ??
                result.extraction ??
                result;

            const formattedContent = typeof content === "string"
                ? content
                : JSON.stringify(content, null, 2);

            const pre = document.createElement("pre");
            pre.textContent = formattedContent;

            const wrapper = document.createElement("div");
            wrapper.className = "ai-result";
            wrapper.appendChild(pre);

            outputElement.replaceChildren(wrapper);
        }

        if (outputStatus) outputStatus.textContent = "ANALYSIS COMPLETED";
    }

    async function runAI(buttonId, url, payload = {}) {
        const button = document.getElementById(buttonId);
        if (!button || !outputElement) return;

        const originalHTML = button.innerHTML;
        button.disabled = true;
        button.innerHTML = `<span class="loading-spinner"></span> Processing...`;

        showLoading(outputElement);

        if (outputStatus) outputStatus.textContent = "GENERATING ANALYSIS";

        try {
            const result = await fetchJSON(url, {
                method: "POST",
                body: JSON.stringify(payload)
            });

            renderAIOutput(result);

        } catch (error) {
            showError(outputElement, error.message);
            if (outputStatus) outputStatus.textContent = "ANALYSIS FAILED";
        } finally {
            button.disabled = false;
            button.innerHTML = originalHTML;
        }
    }

    // Product insights
    document.getElementById("generateProductInsights")
        ?.addEventListener("click", () => {
            const productId = document.getElementById("productInsightId").value.trim();

            if (!productId) {
                showError(outputElement, "Enter a product ID.");
                return;
            }

            runAI(
                "generateProductInsights",
                `/api/ai/product-insights/${encodeURIComponent(productId)}`
            );
        });

    // Cluster summary
    document.getElementById("generateClusterSummary")
        ?.addEventListener("click", () => {
            const clusterLabel = document.getElementById("clusterInsightSelect").value;

            if (!clusterLabel) {
                showError(outputElement, "Select a semantic cluster.");
                return;
            }

            runAI(
                "generateClusterSummary",
                "/api/ai/cluster-summary",
                { cluster_label: clusterLabel }
            );
        });

    // Structured extraction
    document.getElementById("extractFeedback")
        ?.addEventListener("click", () => {
            const productId = document.getElementById("extractionProductId").value.trim();

            if (!productId) {
                showError(outputElement, "Enter a product ID.");
                return;
            }

            runAI(
                "extractFeedback",
                `/api/ai/extract/${encodeURIComponent(productId)}`
            );
        });

    // Product comparison
    document.getElementById("compareProducts")
        ?.addEventListener("click", () => {
            const productA = document.getElementById("compareProductA").value.trim();
            const productB = document.getElementById("compareProductB").value.trim();

            if (!productA || !productB) {
                showError(outputElement, "Enter both product IDs.");
                return;
            }

            if (productA === productB) {
                showError(outputElement, "Select two different products.");
                return;
            }

            runAI(
                "compareProducts",
                "/api/ai/compare",
                { product_a_id: productA, product_b_id: productB }
            );
        });

    // Business recommendations
    document.getElementById("generateRecommendations")
        ?.addEventListener("click", () => {
            runAI(
                "generateRecommendations",
                "/api/ai/business-recommendations"
            );
        });

    // Clear AI output
    document.getElementById("clearAIOutput")
        ?.addEventListener("click", () => {
            if (!outputElement) return;

            outputElement.innerHTML = `
                <div class="output-empty">
                    <span class="empty-symbol">✧</span>
                    <h3>Insights will appear here.</h3>
                    <p>Select an AI workflow above to begin exploring your feedback intelligence.</p>
                </div>
            `;

            if (outputStatus) outputStatus.textContent = "AWAITING ANALYSIS";
        });

    // -----------------------------------------------------
    // Dashboard refresh
    // -----------------------------------------------------

    document.getElementById("refreshDashboard")
        ?.addEventListener("click", () => {
            window.location.reload();
        });

    // -----------------------------------------------------
    // Initialization
    // -----------------------------------------------------

    if (document.getElementById("sentimentChart")) {
        renderCharts();
        loadProducts(true);
    }
});
