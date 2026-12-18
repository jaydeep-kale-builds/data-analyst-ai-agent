# Analytixora - Data Analyst AI Agent

**Evidence-driven analytics. Controlled data cleaning. Automated business insights.**

An end-to-end analytical platform designed to automate repetitive data analyst workflows, from dataset ingestion and quality assessment to exploratory analysis, visualization, business insights and report generation.

The application combines deterministic analytical computation with an optional LLM-powered assistant architecture. Core analytics work without an API key.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-8708%20passed-brightgreen)
![Analytics](https://img.shields.io/badge/Analytics-Evidence%20Driven-blue)

## Live Demo

**[Launch Analytixora](https://analytixora.streamlit.app)**

This release supports CSV and Excel uploads up to 5 MiB,
alongside an included synthetic sales dataset.

Core analytics require no API credentials. Cloud AI
inference remains disabled in public mode.

Files are processed on the hosted server. Only upload data
you are authorized to share. Avoid confidential or sensitive data.

## Business Problem

Data analysts frequently spend considerable time performing repetitive tasks such as:

- Loading and validating datasets.
- Identifying missing values and duplicate records.
- Preparing and cleaning data.
- Computing descriptive statistics and aggregations.
- Creating visualizations.
- Identifying business trends and performance gaps.
- Preparing reports for stakeholders.

This project brings these workflows together in a modular analytical workspace while preserving data integrity, user approval and traceable analytical evidence.

## Key Features

| Capability | Description |
| --- | --- |
| Data ingestion | CSV and Excel loading with file and dataset validation |
| Data quality | Missing values, duplicate detection, structural checks and profiling |
| Controlled cleaning | Policy-driven proposals, explicit approval and execution auditing |
| Statistical analysis | Numerical and categorical summaries, IQR outliers and Pearson correlation |
| Exploratory analysis | Automated profiling, aggregations and chart recommendations |
| Visualization | Interactive Plotly chart artifacts |
| Business insights | Evidence-driven findings, implications and recommendations |
| AI Assistant | Optional LLM orchestration with structured analytical tool calling |
| Report exports | CSV datasets and structured JSON analytical reports |
| Dataset lifecycle | Session identity, revision tracking and stale-result protection |

## System Architecture

```mermaid
flowchart TD
    A[CSV / Excel / Synthetic Sample] --> B[Ingestion and Validation]
    B --> C[Dataset Session]
    C --> D[Data Quality Assessment]
    D --> E[Cleaning Proposal]
    E --> F[Explicit Approval]
    F --> G[Cleaning Execution and Audit]
    G --> C
    C --> H[Analytical Engine]
    H --> I[Statistics and EDA]
    H --> J[Plotly Visualization]
    H --> K[Business Insights]
    C --> L[Optional LLM Orchestrator]
    L --> M[Validated Tool Registry]
    M --> H
    I --> N[Streamlit Workspace]
    J --> N
    K --> N
    L --> N
    N --> O[CSV and JSON Exports]
```

The analytical engine performs deterministic computation. The optional AI assistant accesses analytical capabilities through a restricted tool registry rather than executing arbitrary model-generated code.

## Technology Stack

| Layer | Technologies |
| --- | --- |
| Programming | Python 3.11 |
| Data processing | Pandas, NumPy |
| Analytical database | DuckDB |
| Visualization | Plotly |
| User interface | Streamlit |
| Schema validation | Pydantic |
| Excel ingestion | OpenPyXL |
| LLM integration | OpenAI-compatible Chat Completions workflow using HTTPX and the configured OpenAI endpoint |
| Testing | Pytest |
| Version control | Git |

## Repository Structure

```text
data-analyst-ai-agent/
|-- app/
|   |-- schemas/
|   |-- services/
|   |-- tools/
|   |-- ui/
|   `-- utils/
|-- data/
|   `-- samples/
|-- tests/
|-- docs/
|-- .streamlit/
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- requirements-dev.txt
|-- requirements-ui.txt
|-- streamlit_app.py
`-- README.md
```

## Getting Started

### Prerequisites

- Python 3.11
- Git
- A virtual environment

### Local installation (Windows PowerShell)

Clone or download the repository, then open a terminal in its root directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Launch public demo mode locally

```powershell
$env:PUBLIC_DEMO_MODE = "1"
$env:ENABLE_CLOUD_AI = "0"

python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`.

### Launch the local analytics workspace

```powershell
$env:PUBLIC_DEMO_MODE = "0"
$env:ENABLE_CLOUD_AI = "0"

python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Local mode supports CSV and Excel uploads up to 20 MiB. Core analytical features do not require a paid API.

## Example Workflow

1. Load the synthetic sample dataset or upload a CSV or Excel dataset.
2. Assess data quality.
3. Select appropriate cleaning policies.
4. Review the generated cleaning proposal.
5. Explicitly approve the proposed operations.
6. Run exploratory analysis.
7. Select grouping and measure columns where appropriate.
8. Explore visualizations and evidence-driven business insights.
9. Download the current dataset and analytical reports.

Cleaning changes are revision-tracked. Analytical results are associated with their dataset session and revision.

## Optional AI Assistant

The project includes an optional LLM integration with:

- Structured tool definitions and argument validation.
- Restricted analytical tool execution.
- Explicit external-disclosure consent.
- Request and response size limits.
- Tool-call and execution-round budgets.
- Evidence retention and dataset revision checks.
- Sanitized provider error handling.

Live inference is disabled in the public demo.

For a separately configured local environment, the assistant requires:

- `PUBLIC_DEMO_MODE=0`
- `ENABLE_CLOUD_AI=1`
- `OPENAI_API_KEY` supplied securely through the process environment
- `LLM_MODEL` supplied through the process environment

Never commit API keys or secret configuration files.

Provider integration and orchestration have been exercised with automated tests and simulated provider responses. Successful live OpenAI inference has not yet been verified.

## Testing and Verification

The latest local full regression completed with:

| Metric | Result |
| --- | ---: |
| Automated tests passed | 8,708 |
| Failed tests | 0 |
| Regression execution time | 50.12 seconds |
| Python files syntax-validated | 165 |
| Recorded source fingerprints | 170 |

The suite covers analytical contracts, validation, cleaning safety, numerical edge cases, dataset lifecycle, provider orchestration and Streamlit behavior.

### Run the tests

```powershell
python -m pip install -r requirements-dev.txt

$env:PUBLIC_DEMO_MODE = "0"
$env:ENABLE_CLOUD_AI = "0"

python -m pytest -q -W error::RuntimeWarning
```

## Analytical Acceptance Case Study

A synthetic retail dataset was used to validate the analytical workflow.

| Metric | Result |
| --- | ---: |
| Initial records | 5,050 |
| Attributes | 14 |
| Injected duplicate excess rows | 50 |
| Original missing cells | 101 |
| Whitespace inconsistencies | 40 |
| Final complete-key fixture records | 5,000 |
| Available chart artifacts | 6 |
| Acceptance execution time | 11.482 seconds |
| Net process RSS increase | 26.44 MiB |

The original dataset verified missing-value preservation and conservative duplicate-removal restrictions.

A separate complete-key fixture was prepared by explicitly labeling missing payment methods as Unknown. Sequential cleaning approvals then removed all 50 duplicate excess rows. This fixture preparation was not automatic application imputation.

### Financial reconciliation

| Metric | Verified result |
| --- | ---: |
| Total sales | 45,574,179.45 |
| Total cost | 32,993,953.59 |
| Total profit | 12,580,225.86 |
| Duplicate-related sales overstatement removed | 484,034.08 |
| Highest-performing region | West |
| West revenue contribution | 57.59% |

Financial totals, regional aggregation and CSV round-trip results were reconciled against independent Pandas references.

These are synthetic business figures, not actual company financial data.

Performance measurements represent one local acceptance run, not a formal scalability or peak-memory benchmark.

## Data Safety and Engineering Safeguards

- Explicit approval before executing cleaning proposals.
- Dataset and proposal fingerprint validation.
- Conservative duplicate removal when comparison evidence is incomplete.
- Separate approvals when transformations may affect duplicate equality.
- Session identity and revision tracking.
- Restricted LLM tool execution and validated arguments.
- CSV formula-injection mitigation.
- Ignored environment files, private data directories and Streamlit secrets.
- Public upload limits, Excel expansion limits and privacy warnings.

A pre-publication heuristic scan found no potential credential exposures in 176 current files and 193 reachable historical blobs. This is not a comprehensive security certification.

## Limitations

- Public uploads are limited to 5 MiB; cloud inference remains disabled.
- Duplicate removal can require complete comparison keys and sequential approvals.
- Unresolved duplicate transactions may affect financial totals.
- Missing values are not automatically imputed by the acceptance workflow.
- Business insights are descriptive and do not establish causation.
- LLM-generated conclusions require independent human review.
- Live OpenAI inference remains unverified.
- The original public release passed browser acceptance. The upload-enabled release requires renewed cloud acceptance.
- The project is a portfolio application, not a certified enterprise analytics service.

## Future Scope

- Expanded time-series analysis and forecasting.
- Additional database connectors.
- Enhanced interactive reporting.
- Live LLM acceptance and answer-evidence evaluation.
- Larger-scale performance and concurrency testing.

## Author

**Jaydeep Kale**

Computer Science Engineering graduate, University of Mumbai.

Focused on Data Analytics, Artificial Intelligence and building reliable software systems that solve practical business problems.
