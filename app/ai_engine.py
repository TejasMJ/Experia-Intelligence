
import json
import os
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class AIEngine:
    """Generate customer feedback insights using the Groq API."""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing from the .env file.")

        self.client = Groq(api_key=api_key)
        self.model = "openai/gpt-oss-20b"

    def _generate(self, system_prompt, user_prompt, max_tokens=1200):
        """Generate a response from the configured Groq model."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_completion_tokens=max_tokens,
            reasoning_effort="low",
        )

        return response.choices[0].message.content.strip()

    def generate_product_insights(self, product):
        """Generate insights for an individual product."""
        prompt = f"""
Analyze the following product-level customer feedback.

Product: {product.get('product_name')}
Rating: {product.get('rating')}
Predicted sentiment: {product.get('sentiment')}

Customer feedback:
{product.get('feedback_text', '')}

Provide:
1. Main positive themes.
2. Main negative themes.
3. Important customer concerns.
4. Evidence-grounded improvement opportunities.

Rules:
- Use only the supplied feedback.
- Do not invent product specifications or features.
- Distinguish isolated complaints from recurring themes.
- Do not treat predicted sentiment as verified customer sentiment.
- Clearly state when the feedback is insufficient.
"""
        return self._generate(
            "You are a careful customer feedback analyst. Base every finding on the supplied evidence.",
            prompt,
        )

    def generate_cluster_summary(self, cluster_label, products):
        """Summarize feedback from selected products in a cluster."""
        records = products[
            ["product_name", "rating", "sentiment", "feedback_text"]
        ].to_dict(orient="records")

        prompt = f"""
Analyze the supplied product-level feedback samples.

Cluster: {cluster_label}
Number of supplied product records: {len(records)}

Feedback samples:
{json.dumps(records, ensure_ascii=False, default=str)}

Provide:
1. Recurring positive themes.
2. Recurring negative themes.
3. Product-specific concerns.
4. Potential improvement opportunities.

Rules:
- These are samples, not necessarily the entire cluster.
- Do not generalize sample findings to all products.
- Attribute observations to the supplied products where possible.
- Do not invent specifications or customer experiences.
"""
        return self._generate(
            "You are a customer feedback analyst focused on evidence-grounded cluster summaries.",
            prompt,
        )

    def extract_feedback(self, product):
        """Extract structured positive and negative feedback themes."""
        prompt = f"""
Extract structured information from the following product feedback.

Product: {product.get('product_name')}
Feedback:
{product.get('feedback_text', '')}

Return valid JSON only, using this structure:
{{
    "positive_themes": [],
    "negative_themes": [],
    "customer_complaints": [],
    "improvement_opportunities": [],
    "evidence_limitations": []
}}

Rules:
- Use only information explicitly supported by the feedback.
- Do not invent product defects or features.
- Preserve important context and contradictory experiences.
- Return valid JSON without Markdown fences.
"""
        response = self._generate(
            "You extract customer feedback into accurate, valid JSON.",
            prompt,
            max_tokens=1000,
        )

        return self._parse_json(response)

    def _parse_json(self, response):
        """Parse structured JSON and handle malformed model output."""
        cleaned = response.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1]
            cleaned = cleaned.rsplit("```", 1)[0].strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {
                "error": "The generated response was not valid JSON.",
                "raw_response": response,
            }

    def generate_comparative_analysis(self, product_a, product_b):
        """Compare feedback patterns across two products."""
        prompt = f"""
Compare the following two products using their supplied customer feedback.

PRODUCT A:
{json.dumps(product_a, ensure_ascii=False, default=str)}

PRODUCT B:
{json.dumps(product_b, ensure_ascii=False, default=str)}

Analyze:
1. Positive feedback themes for each product.
2. Negative feedback themes for each product.
3. Important similarities and differences.
4. Evidence-grounded improvement opportunities.

Rules:
- Keep each product's evidence separate.
- Do not assume that products from the same brand share the same characteristics.
- Avoid unsupported performance comparisons.
- Identify differences in product categories where relevant.
"""
        return self._generate(
            "You are a comparative customer experience analyst. Preserve product-level evidence.",
            prompt,
            max_tokens=1600,
        )

    def generate_business_recommendations(self, cluster_summary):
        """Generate structured business recommendations from verified cluster statistics."""
        records = cluster_summary.to_dict(orient="records")

        prompt = f"""
Generate a professional business analysis report using the following
verified product-level cluster statistics.

Cluster data:
{json.dumps(records, ensure_ascii=False, default=str)}

Follow this exact five-section structure.

## 1. Highest-Priority Clusters

Provide a concise introduction explaining the prioritization approach.

Present a Markdown table:

| Rank | Cluster | Product Count | Negative Count | Negative % | Assessment |

Requirements:
- Consider both negative sentiment percentage and product count.
- Highlight clusters with very small samples.
- Explain why extreme percentages from small samples require caution.
- Do not imply that the ranking uses a calculated risk score.

## 2. Customer Experience Risks

Present a Markdown table:

| Risk Area | Supporting Evidence | Potential Business Impact |

Requirements:
- Explain the customer experience concern.
- Include relevant cluster counts and percentages.
- Distinguish observed sentiment from potential business consequences.
- Do not claim churn, margin loss, or brand damage without supporting data.

## 3. Potential Improvement Opportunities

Present a Markdown table:

| Opportunity | Supporting Rationale | Hypothesis |

Requirements:
- Connect every opportunity to an observed finding.
- Clearly label proposed interventions as hypotheses.
- Do not present unverified product defects as established facts.

## 4. Prioritized Business Recommendations

Present recommendations as individually numbered subsections.

Use this format for every recommendation:

### 1. Recommendation title

**Supporting Evidence:** Explain the relevant cluster findings.

**Recommended Action:** Describe the proposed business action.

**Expected Benefit:** State the potential benefit qualitatively without inventing measurable outcomes.

Requirements:
- Prioritize recommendations using the available evidence.
- Make actions specific and practical.
- Avoid repeating identical evidence unnecessarily.

## 5. Evidence Limitations & Further Investigation

### Evidence Limitations

Use a numbered list explaining the limitations of the available data.

### Recommended Further Investigation

Use a numbered list describing practical analyses that could validate the findings.

GENERAL FORMATTING RULES:

- Return clean, properly structured Markdown.
- Use exactly five main sections with consistent heading levels.
- Use bold formatting for important metrics and cluster names.
- Keep table descriptions concise and readable.
- Add appropriate spacing between headings, paragraphs, and tables.
- Avoid excessively long paragraphs.
- Do not repeat the same evidence unnecessarily.
- Maintain a professional business intelligence reporting tone.
- Do not wrap the complete response in Markdown code fences.

ANALYTICAL RULES:

- Use supplied counts and percentages accurately.
- Do not invent dataset size, cluster count, or additional metrics.
- Consider both negative percentage and product count.
- Explicitly qualify clusters with small product counts.
- Do not infer specific product defects from aggregate sentiment alone.
- Distinguish observed findings, potential risks, and hypotheses.
- Do not claim measurable business benefits without supporting data.
- Do not introduce unsupported business conclusions.
"""
        return self._generate(
            "You are a senior business intelligence analyst. Produce structured, "
            "professional, evidence-grounded business reports. Follow the requested "
            "Markdown structure exactly and distinguish verified findings from "
            "interpretations and hypotheses.",
            prompt,
            max_tokens=3000,
        )
