# Multi-Agent RAG System for Data-Driven Decision Support

A Multi-Agent system combining Machine Learning, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to support data-driven business decisions through sales analysis, demand forecasting, recommendations, and automatic validation.

## 1. Project Overview

This project aims to build an intelligent decision-support system based on enterprise data.

It uses multiple specialized agents that collaborate to analyze historical sales, predict future demand, retrieve relevant business information, and generate reliable recommendations.

The system is designed around four agents:

- **Agent 1 – Analysis:** analyzes historical data and identifies important business indicators.
- **Agent 2 – Prediction:** forecasts sales over the next 14 days.
- **Agent 3 – Recommendation:** generates actionable recommendations based on analytical results, predictions, and retrieved documents.
- **Agent 4 – Critic:** checks the reliability of recommendations and requests corrections when necessary.

The final results are presented through an interactive Streamlit dashboard and a generated report.

## 2. System Architecture

### Agent 1 – Data Analysis

**Technology:** Python and Pandas.

This agent performs descriptive analysis of business data, including:

- Sales growth and trends.
- Promotion analysis.
- Potential stock shortages.
- Anomaly identification.
- Key statistical indicators.

Its objective is to provide a clear understanding of historical business performance.

### Agent 2 – Sales Prediction

**Model:** HistGradientBoostingRegressor (Scikit-learn).

This agent predicts sales directly over a 14-day forecasting horizon.

Its main responsibilities are:

- Analyze historical sales patterns.
- Generate 14-day sales forecasts.
- Evaluate predictions using three historical validation periods.
- Provide forecasting results to the recommendation process.

### Agent 3 – Recommendation

**LLM:** Gemini Flash Latest, with a rule-based fallback.

This agent transforms analytical and forecasting results into practical business recommendations.

It uses the RAG component to retrieve relevant information from business documents and support its recommendations with evidence.

When an LLM is unavailable, the system can use predefined rules as a fallback.

### Agent 4 – Critic

**Validation:** Python controls and Groq.

This agent acts as a validation layer before recommendations are delivered.

It checks:

- The consistency of numerical results.
- The relevance and validity of supporting evidence.
- Compliance with predefined business rules.
- The reliability of generated recommendations.

The critic uses a different LLM provider from the recommendation agent to reduce the risk of automatic self-validation.

## 3. Multi-Agent Workflow

The system follows a coordinated workflow:

1. Business data and documents are provided to the system.
2. Agent 1 (Analysis) and Agent 2 (Prediction) execute in parallel.
3. The RAG component retrieves relevant information from business documents after the analytical and forecasting results are available.
4. Agent 3 (Recommendation) generates business actions using the available evidence.
5. Agent 4 (Critic) validates the generated recommendations.
6. If corrections are required, the critic sends feedback to Agent 3.
7. The revision process is limited to a maximum of two rounds.
8. Validated recommendations are displayed in the dashboard and included in the report.

### Key Architectural Principles

**Parallel execution:** Agents 1 and 2 operate simultaneously to reduce execution time.

**Iterative validation:** Agent 4 can request corrections from Agent 3, with a maximum of two revision rounds.

**Traceability:** The execution time, duration, and result of each agent are recorded to support monitoring and analysis.

## 4. RAG Component

Retrieval-Augmented Generation (RAG) connects the language model to relevant business documents.

Instead of relying exclusively on the LLM's general knowledge, the system retrieves contextual information that can support the generated recommendations.

The RAG component helps to:

- Retrieve relevant business information.
- Provide contextual evidence to the recommendation agent.
- Improve the relevance of generated recommendations.
- Support more transparent and traceable decision-making.

## 5. Technologies Used

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Forecasting model | HistGradientBoostingRegressor |
| Multi-agent orchestration | LangGraph |
| Generative AI | Gemini, Groq |
| RAG | Retrieval-Augmented Generation |
| Dashboard | Streamlit |
| Visualization | Plotly, Matplotlib |
| Configuration | Python-dotenv |
| Testing | Pytest |

## 6. Repository Structure

```text
multi-agent-rag-decision-support/
│
├── .streamlit/                 # Streamlit configuration
├── assets/                     # Dashboard assets
├── business_docs/              # Business documents for RAG
├── data/
│   └── raw/                    # Raw datasets
├── decision_system/             # Core decision-support system
├── outputs/                    # Generated outputs
├── tests/                      # Project tests
│
├── .env.example                # Example environment configuration
├── .gitignore                  # Git ignored files
├── README.md                   # Project documentation
├── app.py                      # Streamlit application
├── decision_system_colab.ipynb # Google Colab notebook
├── requirements.txt            # Python dependencies
└── run_pipeline.py             # Pipeline execution script
```

## 7. Installation and Configuration

### Prerequisites

- Python 3.10 or a compatible version.
- pip.
- Git.
- API keys for the selected LLM providers, when using cloud-based models.

### Step 1 – Clone the repository

```bash
git clone https://github.com/NadaBelaid/multi-agent-rag-decision-support.git
```

Navigate to the project directory:

```bash
cd multi-agent-rag-decision-support
```

### Step 2 – Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Configure environment variables

Create a `.env` file from the provided example.

**Windows:**

```bash
copy .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Open `.env` and configure the required API keys:

```env
LLM_PROVIDER=gemini
LLM_MODEL=

CRITIC_PROVIDER=groq
CRITIC_MODEL=openai/gpt-oss-120b

GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

The system also provides configuration options for Ollama and a rule-based fallback.

**Security note:** Never publish your `.env` file or expose API keys in a public repository.

## 8. Running the Application

After installing the dependencies and configuring the environment, launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this address in your browser to access the application.

## 9. Google Colab Notebook

The project also includes a Google Colab notebook:

`decision_system_colab.ipynb`

The notebook provides an alternative environment for working with the project in Google Colab.

Open the notebook in Google Colab and follow its execution cells to configure the environment, provide the required project and dataset files, and execute the workflow.

API keys should be configured securely using Colab Secrets rather than written directly in notebook cells.

## 10. Dashboard and Results

The Streamlit interface provides a visual environment for exploring the system's results.

It brings together:

- Business analysis.
- Sales forecasting.
- Agent recommendations.
- Critical validation.
- Agent execution monitoring.
- Generated reports.

The dashboard helps users understand the results and follow the decision-making process.

## 11. Project Objectives

The main objectives are to:

- Combine Machine Learning and Generative AI in a unified decision-support system.
- Automate business data analysis and sales forecasting.
- Generate evidence-based business recommendations.
- Improve recommendation reliability through an independent critic agent.
- Provide traceability and visibility into multi-agent execution.
- Facilitate data-driven decision-making through an interactive dashboard.



*Multi-Agent RAG System for Data-Driven Decision Support.*