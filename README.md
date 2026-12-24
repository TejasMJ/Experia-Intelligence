# Experia Intelligence 🧠
### AI-Powered Customer Feedback Intelligence Platform

Experia Intelligence is an AI-powered customer feedback intelligence platform designed to transform aggregated product feedback into structured insights, semantic themes, sentiment analysis, and actionable business intelligence.

The project combines natural language processing, semantic embeddings, unsupervised clustering, pretrained sentiment classification, and Large Language Model (LLM) integration to develop an intelligent feedback analysis platform.

It uses Python and Pandas for data processing, Sentence Transformers for semantic representation, MiniBatchKMeans for feedback clustering, DistilBERT for sentiment classification, Flask for application development, and the Groq API for generative AI-powered analysis.

The platform enables users to explore product-level feedback, investigate semantic clusters, examine sentiment patterns, generate structured feedback summaries, compare product experiences, and obtain AI-powered business recommendations supported by aggregated feedback evidence.

---

## 🌟 Key Features

- Comprehensive customer feedback data understanding and exploration.
- Data cleaning, preparation, and feature engineering.
- Product-level feedback aggregation and analysis.
- Text preprocessing and normalization.
- Semantic embedding generation using Sentence Transformers.
- Precomputed semantic embeddings for efficient inference.
- Unsupervised feedback clustering using MiniBatchKMeans.
- Semantic theme identification and cluster labeling.
- Pretrained DistilBERT-based sentiment classification.
- Sentiment confidence analysis.
- Rating and predicted sentiment comparison.
- Cluster-level sentiment distribution analysis.
- Identification of feedback clusters requiring attention.
- Product-level feedback exploration.
- Semantic theme and cluster-level analysis.
- AI-generated product feedback insights.
- AI-powered cluster-level feedback summaries.
- Structured feedback extraction using LLMs.
- Comparative product feedback analysis.
- AI-generated business recommendations.
- Evidence-oriented GenAI prompt design.
- Manual evaluation of generated AI outputs.
- Flask-based web application.
- Interactive dashboard and AI insights interface.
- REST API endpoints for feedback and AI workflows.
- Automated testing of data, feedback, AI, and application components.

---

## 🗂️ Project Structure

```text
Experia-Intelligence/
│
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── data_engine.py
│   ├── feedback_engine.py
│   ├── ai_engine.py
│   │ 
│   ├── templates/
│   │   ├── index.html
│   │   ├── dashboard.html
│   │   └── insights.html
│   │
│   └── static/
│       ├── css/
│       │   └── style.css
│       ├── js/
│       │   └── app.js
│       └── images/
│
├── data/
│   ├── raw/
│   │
│   └── processed/
│       └── amazon_feedback_intelligence.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preparation.ipynb
│   ├── 04_feedback_intelligence.ipynb
│   ├── 05_genai_experiments.ipynb
│   └── 06_genai_evaluation.ipynb
│
├── artifacts/
│   ├── embeddings/
│   │   └── feedback_embeddings.npy
│   │
│   ├── clustering/
│   │   └── semantic_cluster_model.joblib
│   │
│   └── genai/
│       ├── genai_experiment_outputs.json
│       ├── genai_evaluation_scores.csv
│       ├── genai_experiment_summary.csv
│       └── genai_dimension_summary.csv
│
├── reports/
│   └── figures/
│
├── tests/
│   ├── conftest.py
│   ├── test_data_engine.py
│   ├── test_feedback_engine.py
│   ├── test_ai_engine.py
│   └── test_routes.py
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── run.py
└── README.md
```

---

## 🏗️ Project Architecture

```text
                  Product-Level Feedback Dataset
                              |
                              v
                     Data Understanding
                              |
                              v
                     Exploratory Analysis
                              |
                              v
                      Data Preparation
                              |
                              v
                  Processed Feedback Dataset
                              |
               +--------------+--------------+
               |              |              |
               v              v              v
        Text Embeddings  Sentiment Model  Feedback Features
               |              |              |
               v              v              |
       Semantic Clustering  Sentiment Labels |
               |              |              |
               +--------------+--------------+
                              |
                              v
                   Feedback Intelligence
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
          Product-Level  Cluster-Level  Sentiment
            Analysis       Analysis     Analysis
                |             |             |
                +-------------+-------------+
                              |
                              v
                         AI Engine
                              |
               +--------------+--------------+
               |              |              |
               v              v              v
          Product Insights  Cluster Summary  Feedback
                                            Extraction
               |              |              |
               +--------------+--------------+
                              |
                 +------------+------------+
                 |                         |
                 v                         v
          Product Comparison       Business Recommendations
                 |                         |
                 +------------+------------+
                              |
                              v
                     Flask Web Application
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
             Dashboard     AI Insights   Product Explorer
                |             |             |
                +-------------+-------------+
                              |
                              v
                  Customer Feedback Intelligence
```

The architecture separates data processing, machine learning, feedback intelligence, and generative AI functionality into dedicated components.

Semantic embeddings and clustering are computed during the analytical workflow and reused by the application rather than being retrained for every request.

---

## 📊 Dataset Overview

**Dataset:** Amazon Product Feedback Dataset

The project uses a processed product-level feedback dataset derived from Amazon product information and customer review content.

The dataset combines product information and associated feedback into a consolidated representation for each product. This enables analysis of aggregated customer experiences rather than treating individual review rows as independent application records.

### Dataset Characteristics

| Metric | Value |
|---|---:|
| Total Product Records | 1,351 |
| Processed Columns | 28 |
| Unique Product IDs | 1,351 |
| Duplicate Product IDs | 0 |
| Semantic Clusters | 11 |
| Named Feedback Themes | 10 |
| Sentiment Categories | 2 |
| Non-Empty Aggregated Feedback Records | 1,351 |

### Major Data Attributes

| Category | Attributes |
|---|---|
| Product Information | Product ID, Product Name, Category |
| Pricing Information | Discounted Price, Actual Price, Discount Percentage |
| Product Ratings | Rating, Rating Count |
| Product Description | About Product |
| Customer Feedback | Review Titles, Review Content |
| Aggregated Feedback | Feedback Text |
| Text Features | Feedback Length, Feedback Word Count |
| Semantic Analysis | Feedback Cluster, Cluster Label |
| Sentiment Analysis | Sentiment, Sentiment Confidence |
| Rating Comparison | Rating Sentiment |

### Data Preparation

The data preparation workflow included:

- Standardization of column names.
- Handling missing and inconsistent values.
- Removal of duplicate product records.
- Cleaning and normalization of customer feedback text.
- Removal of unnecessary URLs and unwanted text patterns.
- Consolidation of review information at product level.
- Creation of combined feedback text.
- Calculation of feedback length and word count.
- Preparation of sentiment and clustering attributes.
- Validation of processed records and unique product identifiers.

The final processed dataset contains 1,351 product-level records and 28 columns.

**Processed dataset location:**

`data/processed/amazon_feedback_intelligence.csv`

**Important distinction:** The 1,351 records represent aggregated product-level feedback records, not 1,351 individual customer reviews.

---

## 🧹 Natural Language Processing

The NLP component transforms aggregated customer feedback into representations suitable for semantic analysis and machine learning.

### Text Preprocessing

The preprocessing workflow prepares feedback text for downstream analysis.

Key operations include:

- Text normalization.
- URL removal.
- Whitespace normalization.
- Missing text handling.
- Feedback consolidation.
- Text length calculation.
- Word count calculation.

The resulting feedback text provides a standardized input for semantic embedding generation and sentiment classification.

---

## 🧠 Semantic Feedback Intelligence

Experia Intelligence uses semantic embeddings and unsupervised clustering to discover recurring themes across product-level feedback.

### Semantic Embedding Generation

The project uses the pretrained Sentence Transformer model:

`BAAI/bge-small-en-v1.5`

The model converts aggregated feedback text into dense numerical representations.

| Metric | Value |
|---|---:|
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Dimensions | 384 |
| Total Embeddings | 1,351 |
| Data Type | float32 |
| Normalization | L2 Normalized |

The generated embeddings are saved and reused by subsequent analytical components.

**Artifact location:**

`artifacts/embeddings/feedback_embeddings.npy`

### Semantic Clustering

MiniBatchKMeans is used to group semantically similar product feedback representations.

The selected clustering configuration contains 11 clusters.

| Parameter | Configuration |
|---|---|
| Algorithm | MiniBatchKMeans |
| Number of Clusters | 11 |
| Input Features | 384-dimensional embeddings |
| Silhouette Score | Approximately 0.13 |
| Saved Model | semantic_cluster_model.joblib |

The clustering model is saved for reuse by the application.

**Artifact location:**

`artifacts/clustering/semantic_cluster_model.joblib`

### Identified Feedback Themes

The clustering workflow identified the following semantic themes:

| Cluster | Feedback Theme |
|---:|---|
| 0 | General Product Satisfaction |
| 1 | Smartwatch Experience |
| 2 | Computer Accessories |
| 3 | Product Usability |
| 4 | Water and Heating Appliances |
| 5 | Smartphone Experience |
| 6 | Audio Quality and Performance |
| 7 | General Product Quality |
| 8 | Smartphone Service and Camera |
| 9 | Television Experience |
| 10 | Charging Accessories |

These themes provide an analytical framework for investigating recurring product experiences and identifying areas that may require further attention.

The silhouette score indicates modest cluster separation. Therefore, the identified themes should be interpreted as exploratory semantic groupings rather than perfectly separated categories.

---

## 💬 Sentiment Analysis

The sentiment analysis component uses a pretrained transformer model to classify aggregated product feedback into positive and negative sentiment categories.

**Model:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`

The model produces sentiment predictions and associated confidence scores.

### Sentiment Distribution

| Sentiment | Product Records | Percentage |
|---|---:|---:|
| Positive | 869 | 64.32% |
| Negative | 482 | 35.68% |
| **Total** | **1,351** | **100%** |

<details>
<summary>Sentiment distribution</summary>

```text
Positive  ████████████████████████████████ 64.32%
Negative  ██████████████████               35.68%
```

</details>

### Sentiment Analysis Capabilities

- Positive and negative sentiment classification.
- Sentiment confidence analysis.
- Product-level sentiment exploration.
- Cluster-level sentiment distribution.
- Comparison of predicted sentiment with rating-derived sentiment.
- Identification of clusters with higher negative sentiment proportions.
- Identification of products with lower prediction confidence.

### Rating and Sentiment Comparison

The project compares model-predicted sentiment with sentiment derived from product ratings.

The observed agreement between these two indicators is approximately 66.03%.

This comparison is used as an analytical consistency check. Product ratings are not treated as verified sentiment ground truth, and the agreement percentage should not be interpreted as the model's classification accuracy.

### Sentiment Analysis Considerations

- The sentiment model is pretrained and not fine-tuned on the project dataset.
- Sentiment predictions are model-generated estimates.
- The classifier uses binary positive and negative categories.
- Long input text is subject to the model's 512-token input limit.
- Confidence scores represent model confidence, not verified prediction accuracy.

---

## 📈 Exploratory Data Analysis

The exploratory analysis investigates product-level feedback distributions, sentiment patterns, and semantic cluster characteristics.

### Univariate Analysis

Examines individual dataset attributes.

- Product rating distribution.
- Sentiment distribution.
- Feedback length distribution.
- Feedback word count distribution.
- Product category distribution.
- Semantic cluster distribution.
- Sentiment confidence distribution.

### Bivariate Analysis

Examines relationships between two variables.

- Product ratings versus predicted sentiment.
- Feedback length versus sentiment.
- Sentiment versus semantic clusters.
- Product ratings versus sentiment confidence.
- Product categories versus sentiment patterns.

### Multivariate Analysis

Investigates interactions across multiple attributes.

- Cluster-level positive and negative sentiment distribution.
- Product category and cluster relationships.
- Feedback characteristics across semantic themes.
- Rating, sentiment, and confidence relationships.
- Identification of clusters with relatively higher negative sentiment proportions.

The analysis combines descriptive statistics, numerical summaries, and visualizations to identify recurring patterns and potential business concerns.

---

## 🔎 Feedback Intelligence Engine

The feedback intelligence engine combines processed data, sentiment predictions, and semantic cluster information to generate structured analytical outputs.

### Product-Level Analysis

Enables exploration of aggregated feedback associated with individual products.

The analysis includes:

- Product information.
- Aggregated customer feedback.
- Predicted sentiment.
- Sentiment confidence.
- Assigned semantic cluster.
- Associated feedback theme.

### Cluster-Level Analysis

Provides an overview of products grouped under the same semantic theme.

The engine supports:

- Product counts by cluster.
- Positive and negative sentiment counts.
- Negative sentiment proportions.
- Cluster-level comparisons.
- Identification of priority feedback themes.
- Retrieval of representative product-level feedback samples.

### Priority Cluster Identification

Clusters can be examined using their negative sentiment proportions and product counts.

| Feedback Theme | Product Records | Negative Sentiment |
|---|---:|---:|
| Smartphone Service and Camera | 8 | 100.00% |
| Water and Heating Appliances | 146 | 53.42% |
| Smartphone Experience | 72 | 52.78% |
| Audio Quality and Performance | 96 | 44.79% |
| Television Experience | 166 | 43.37% |
| General Product Satisfaction | 152 | 35.53% |
| Smartwatch Experience | 63 | 33.33% |
| Computer Accessories | 178 | 29.21% |
| Product Usability | 149 | 28.86% |
| Charging Accessories | 200 | 25.50% |
| General Product Quality | 121 | 18.18% |

The Smartphone Service and Camera cluster contains only eight products. Its 100% negative sentiment proportion should therefore be interpreted cautiously because of the small sample size.

These cluster-level indicators help identify themes for further investigation. They do not independently establish the causes of customer dissatisfaction.

---

## 🤖 Generative AI-Powered Feedback Intelligence

Experia Intelligence integrates the Groq API to generate natural language insights from structured product-level feedback and analytical context.

**LLM:** `openai/gpt-oss-20b`

The AI engine uses dedicated prompts and prepared feedback information to generate structured outputs for different analytical workflows.

### 1. Product Feedback Insights

Generates a structured overview of an individual product's aggregated feedback.

The output focuses on:

- Overall customer experience.
- Positive feedback themes.
- Negative feedback themes.
- Recurring concerns.
- Potential improvement opportunities.

### 2. Cluster-Level Summary

Summarizes a selected semantic feedback cluster using its aggregated statistics and representative product-level feedback examples.

The objective is to provide a readable interpretation of the dominant feedback theme and its associated sentiment patterns.

### 3. Structured Feedback Extraction

Extracts structured information from aggregated product feedback.

The workflow uses LLM-generated structured outputs to organize relevant feedback observations into a consistent format.

### 4. Comparative Feedback Analysis

Compares two products using their aggregated feedback information.

The analysis supports:

- Positive feedback comparisons.
- Negative feedback comparisons.
- Shared customer concerns.
- Differences in product experiences.
- Potential areas for further investigation.

### 5. Business Recommendations

Generates business-oriented recommendations using cluster-level statistics and feedback information.

The output is intended to help identify potential areas for product and customer experience improvement.

Recommendations that are not directly established by the feedback should be treated as hypotheses requiring further validation.

### GenAI Experimentation

Five generative AI experiments were implemented and their outputs were saved for subsequent evaluation.

| Experiment | Workflow |
|---|---|
| 01 | Product-Level Feedback Insights |
| 02 | Cluster-Level Feedback Summary |
| 03 | Structured Feedback Extraction |
| 04 | Comparative Feedback Analysis |
| 05 | Business Recommendations |

**Saved outputs:**

`artifacts/genai/genai_experiment_outputs.json`

The application uses these analytical capabilities through dedicated Flask API endpoints.

---

## 🧪 Generative AI Evaluation

The project includes a manual evaluation framework to assess the quality and reliability of generated AI outputs.

Five GenAI workflows were evaluated across six dimensions.

### Evaluation Dimensions

| Dimension | Description |
|---|---|
| Factual Consistency | Alignment with available numerical and feedback information |
| Evidence Groundedness | Support from the provided analytical evidence |
| Relevance | Relevance to the requested analytical task |
| Completeness | Coverage of important information |
| Actionability | Practical usefulness of generated insights |
| Unsupported Claims | Extent to which unsupported statements were avoided |

Each dimension was scored on a scale of 1 to 5. A higher score for Unsupported Claims indicates fewer unsupported statements.

### Experiment Evaluation Results

| Experiment | Average Score |
|---|---:|
| Product-Level Feedback Insights | 3.33 |
| Cluster-Level Feedback Summary | 3.50 |
| Structured Feedback Extraction | 3.83 |
| Comparative Feedback Analysis | 3.83 |
| Business Recommendations | 3.17 |
| **Overall Average** | **3.53 / 5** |

### Evaluation by Dimension

| Evaluation Dimension | Average Score |
|---|---:|
| Relevance | 5.00 |
| Completeness | 3.80 |
| Factual Consistency | 3.40 |
| Actionability | 3.20 |
| Evidence Groundedness | 3.20 |
| Unsupported Claims | 2.60 |

### Key Evaluation Findings

- Relevance was consistently strong across all five workflows.
- Structured extraction and comparative analysis achieved the highest average scores.
- Evidence groundedness requires improvement.
- Some generated responses included claims that were not sufficiently supported by the supplied feedback.
- Structured JSON generation was not consistently reliable.
- Some business recommendations required better alignment with actual cluster statistics.
- Small sample sizes need to be considered when interpreting cluster-level results.

**Overall evaluation score: 3.53 / 5**

The evaluation was conducted manually using predefined criteria. It was not an automated LLM-as-a-judge evaluation.

### Evaluation Artifacts

```text
artifacts/genai/
│
├── genai_evaluation_scores.csv
├── genai_experiment_summary.csv
└── genai_dimension_summary.csv
```

---

## 🌐 Flask Web Application

Experia Intelligence integrates its data and AI components into a Flask-based web application.

The application provides a centralized interface for exploring feedback intelligence and accessing generative AI workflows.

### Application Components

**Dashboard**

- Product-level feedback overview.
- Sentiment distribution.
- Semantic cluster distribution.
- Feedback intelligence summaries.
- Product exploration.

**AI Insights**

- Product feedback insights.
- Cluster-level summaries.
- Structured feedback extraction.
- Comparative product analysis.
- Business recommendation generation.

**Product Explorer**

- Product search.
- Sentiment-based filtering.
- Semantic cluster filtering.
- Product-level feedback inspection.

### Backend API

The Flask backend exposes endpoints for:

- Feedback overview.
- Cluster information.
- Sentiment distribution.
- Product exploration.
- Individual product feedback.
- Cluster feedback samples.
- Product-level AI insights.
- Cluster-level AI summaries.
- Structured feedback extraction.
- Comparative feedback analysis.
- Business recommendations.
- GenAI evaluation information.

The application separates analytical processing from presentation logic through dedicated data, feedback, and AI engine modules.

---

## 🧪 Testing & Validation

Experia Intelligence includes an automated testing framework using Pytest.

The tests validate the data engine, feedback engine, AI engine, and Flask application routes.

### Testing Coverage

| Test Module | Validation Area |
|---|---|
| `test_data_engine.py` | Dataset loading, embeddings, clustering artifacts, evaluation artifacts, data summaries, and product search |
| `test_feedback_engine.py` | Feedback overview, cluster insights, priority clusters, sentiment analysis, product lookup, and filtering |
| `test_ai_engine.py` | AI engine initialization, response generation, JSON parsing, product insights, cluster summaries, extraction, comparison, and recommendations |
| `test_routes.py` | Flask pages, API endpoints, invalid requests, missing products, and request validation |

### Automated Testing Results

| Test Module | Tests |
|---|---:|
| Data Engine | 15 |
| Feedback Engine | 18 |
| AI Engine | 11 |
| Flask Routes | 15 |
| **Total** | **59** |

<details>
<summary>Final test execution</summary>

```text
tests/test_ai_engine.py       11 passed
tests/test_data_engine.py     15 passed
tests/test_feedback_engine.py 18 passed
tests/test_routes.py          15 passed

59 passed
```

</details>

### Code Coverage

The application was also evaluated using pytest-cov.

| Module | Coverage |
|---|---:|
| `app/__init__.py` | 100% |
| `app/ai_engine.py` | 100% |
| `app/feedback_engine.py` | 100% |
| `app/data_engine.py` | 93% |
| `app/routes.py` | 65% |
| **Overall Coverage** | **82%** |

**Final Automated Test Result: 59 Passed**

**Overall Code Coverage: 82%**

The test suite uses mocked Groq responses for AI engine unit tests, avoiding unnecessary external API calls during automated testing.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| NLP | Natural Language Processing |
| Semantic Embeddings | Sentence Transformers |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Sentiment Analysis | Hugging Face Transformers |
| Sentiment Model | DistilBERT |
| Machine Learning | Scikit-learn |
| Clustering | MiniBatchKMeans |
| Model Persistence | Joblib |
| Generative AI | Groq API |
| Language Model | openai/gpt-oss-20b |
| Prompt Engineering | Structured Prompt Design |
| Web Framework | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Testing | Pytest, pytest-cov |
| Environment Management | Python Virtual Environment, python-dotenv |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

## 🚀 Installation & Usage

### Clone the Repository

```cmd
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Experia-Intelligence
```

### Create a Virtual Environment

```cmd
python -m venv .venv
```

### Activate the Environment

**Windows:**

```cmd
.venv\Scripts\activate
```

### Install Dependencies

```cmd
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root and configure your Groq API credentials.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Keep API credentials private and ensure `.env` is excluded from version control.

### Prepare the Project Artifacts

Ensure the processed dataset and precomputed analytical artifacts are available in their respective directories.

```text
data/processed/amazon_feedback_intelligence.csv

artifacts/
├── embeddings/
│   └── feedback_embeddings.npy
│
├── clustering/
│   └── semantic_cluster_model.joblib
│
└── genai/
    └── genai_experiment_outputs.json
```

### Run the Flask Application

```cmd
python run.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000/
```

### Run Automated Tests

```cmd
python -m pytest -v
```

### Run Tests with Coverage

```cmd
python -m pytest --cov=app --cov-report=term-missing
```

---

## 📌 Project Highlights

- Developed an end-to-end AI-powered customer feedback intelligence platform.
- Processed 1,351 unique product-level feedback records.
- Created a structured dataset containing 28 processed attributes.
- Implemented a complete NLP preprocessing workflow.
- Generated 384-dimensional semantic embeddings.
- Implemented unsupervised semantic clustering using MiniBatchKMeans.
- Identified 11 semantic clusters and 10 descriptive feedback themes.
- Integrated pretrained DistilBERT sentiment classification.
- Analyzed positive and negative sentiment patterns.
- Developed a reusable feedback intelligence engine.
- Implemented product-level and cluster-level analytical workflows.
- Designed five distinct GenAI feedback analysis workflows.
- Integrated Groq-powered LLM functionality.
- Implemented structured feedback extraction and comparative analysis.
- Evaluated generated AI outputs across six quality dimensions.
- Built a Flask web application with interactive interfaces.
- Implemented automated tests across four application components.
- Achieved 59 passing automated tests.
- Achieved 82% overall application code coverage.

---

## ⚠️ Limitations & Future Enhancements

### Current Limitations

- The application analyzes aggregated product-level feedback rather than individual customer reviews.
- Semantic clustering provides exploratory groupings and does not guarantee perfectly separated themes.
- The silhouette score indicates modest cluster separation.
- The sentiment model is pretrained and has not been fine-tuned on domain-specific product feedback.
- Sentiment predictions are estimates and are not verified ground-truth labels.
- Sentiment confidence does not represent classification accuracy.
- The rating and sentiment agreement measure is not a substitute for labeled evaluation data.
- Some semantic clusters contain relatively few products.
- GenAI outputs may contain unsupported claims or inaccurate interpretations.
- Structured output generation requires additional validation.
- Business recommendations require human review and contextual validation.
- Live AI functionality depends on Groq API availability and usage limits.
- GenAI evaluation was performed manually and may involve evaluator subjectivity.

### Future Enhancements

- Domain-specific sentiment model evaluation and improvement.
- More advanced semantic clustering techniques.
- Automated cluster quality evaluation.
- Improved evidence-grounded generation.
- Stronger structured output validation.
- Automated detection of unsupported AI claims.
- More robust feedback theme extraction.
- Product category-level intelligence.
- Advanced comparative product analysis.
- Time-based customer feedback trend analysis, subject to availability of suitable temporal data.
- Exportable AI-generated feedback reports.
- Expanded application test coverage.
- Enhanced recommendation prioritization and validation.

---

## 👨‍💻 Author

**Tejas Jadhav**

- GitHub: [@TejasMJ](https://github.com/TejasMJ)
- LinkedIn: [Tejas Jadhav](https://www.linkedin.com/in/tejas-m-jadhav/)

---

*Experia Intelligence | AI-Powered Customer Feedback Intelligence Platform*
