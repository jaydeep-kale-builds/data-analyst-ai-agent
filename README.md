# Data Analyst AI Agent

An intelligent, agent-powered data analytics platform designed to automate routine data analyst responsibilities and generate accurate, transparent and evidence-backed business insights.

## Project Vision

Build an autonomous analytical assistant capable of understanding datasets, performing analytical operations, generating visualizations and delivering actionable business insights through natural language interaction.

## Project Objectives

- Automated dataset ingestion and validation
- Data profiling and quality assessment
- Intelligent data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Statistical and business metric calculations
- Natural language to SQL conversion
- Automated data visualization
- Evidence-backed business insight generation
- Agentic AI orchestration
- Retrieval-Augmented Generation (RAG)
- Automated analytical report generation
- Numerical verification and evaluation

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| DuckDB | Analytical SQL engine |
| Plotly | Interactive visualizations |
| OpenPyXL | Excel file processing |
| Pydantic | Data validation |
| Pytest | Automated testing |
| LangGraph | Agent orchestration (Planned) |
| FastAPI | Backend API (Planned) |
| Streamlit | User interface (Planned) |
| LLM APIs | Natural language reasoning (Planned) |

## Project Architecture

The application follows a modular architecture that separates data ingestion, profiling, cleaning, statistical analysis, visualization, validation and AI orchestration.

## Engineering Principles

- Accuracy before autonomy
- Deterministic numerical calculations
- Modular and maintainable code
- Evidence-backed analytical insights
- Secure handling of business data
- Reproducible analytical workflows
- Automated testing and validation
- Human oversight for critical decisions

## Development Roadmap

- [x] Python environment setup
- [x] Dependency installation
- [x] Git repository initialization
- [x] Project directory structure
- [ ] Data ingestion engine
- [ ] Data profiling engine
- [ ] Data cleaning engine
- [ ] Exploratory data analysis engine
- [ ] Visualization engine
- [ ] SQL analytics engine
- [ ] LLM integration
- [ ] Agentic AI orchestration
- [ ] Validation and evaluation
- [ ] RAG integration
- [ ] Backend API
- [ ] User interface
- [ ] Production deployment

## Installation

Create and activate a Python virtual environment.

Install the project dependencies:

`python -m pip install -r requirements.txt`

## Current Development Status

Version 0.1.1 — Core Analytics Engine

Status: Under development.
## Version 0.1.1 — Data Ingestion Engine

### Implemented Features

- Centralized logging with automatic file rotation.
- CSV and XLSX dataset ingestion.
- File existence, format and size validation.
- Empty dataset detection.
- Configurable CSV encoding.
- Excel worksheet selection.
- Structured exception handling.
- Dataset metadata extraction.
- Command-line application interface.
- Configurable dataset preview.

### Quality Assurance

- 27 automated ingestion tests passed.
- 100% test pass rate.
- 96% ingestion code coverage.
- Verified numerical accuracy on synthetic datasets.
- Verified consistency between equivalent CSV and Excel datasets.

### Usage

```bash
python main.py
python main.py --file data/samples/sample_sales.csv
python main.py --preview 3
python main.py --help
```

### Upcoming Milestone

Version 0.1.2 — Data Profiling Engine.
## Author

Jaydeep Kale