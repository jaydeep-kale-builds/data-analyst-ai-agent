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

---

## Version 0.1.2 — Data Profiling Engine

The Data Profiling Engine automatically examines datasets,
identifies data quality issues, detects semantic column types,
and generates structured statistical summaries without
modifying the original dataset.

### Implemented Features

#### Dataset Ingestion

- CSV and Excel file support
- Configurable file size validation
- Character encoding support
- Excel worksheet selection
- Dataset metadata extraction
- Controlled exception handling

#### Data Profiling

- Dataset dimensions and memory usage
- Missing value detection
- Data completeness analysis
- Duplicate row detection
- Column cardinality analysis
- Constant column detection
- All-missing column detection
- Physical data type identification
- Heuristic semantic data type detection

#### Supported Semantic Types

- Numerical
- Categorical
- Identifier
- Datetime
- Boolean
- Text
- Unknown
- Unsupported

#### Numerical Statistics

- Count
- Sum
- Mean
- Median
- Standard deviation
- Minimum and maximum
- Range
- First quartile (Q1)
- Third quartile (Q3)
- Interquartile range (IQR)
- Non-finite value detection

#### Numerical Reliability

- Missing value handling
- Positive and negative infinity handling
- Exact integer summation
- Floating-point overflow protection
- Nullable Pandas data type support
- Strict JSON serialization
- Original dataset preservation

#### Data Quality Warnings

- Duplicate records
- Missing values
- High missing-value percentages
- Constant columns
- Entirely missing columns
- Non-finite numerical values

#### Report Export

- Human-readable dataset profiles
- Structured JSON reports
- UTF-8 and Unicode support
- Automatic output directory creation
- Atomic report publication
- Existing report overwrite protection
- Temporary file cleanup
- Concurrent publication protection
- Controlled filesystem failure handling

#### Centralized Logging

- Configurable logging levels
- Shared logging handlers
- Rotating log files
- Thread-safe handler initialization
- Duplicate handler prevention
- Separation of application logs and JSON output

---

## Command-Line Usage

Run the application:

```bash
python main.py
```

Display the application version:

```bash
python main.py --version
```

Load a custom dataset:

```bash
python main.py --file data/samples/sample_sales.csv
```

Generate a dataset profile:

```bash
python main.py --profile
```

Profile a dataset containing data quality issues:

```bash
python main.py --file data/samples/dirty_sales.csv --profile
```

Generate structured JSON output:

```bash
python main.py --profile-json
```

Export a JSON profile:

```bash
python main.py --profile --export-profile reports/profile.json
```

Disable the dataset preview:

```bash
python main.py --profile --preview 0
```

Display all available options:

```bash
python main.py --help
```

---

## Automated Testing

The project uses Pytest for unit testing, integration testing,
regression testing, concurrency testing, and fault injection.

| Test Module | Tests Passed |
|---|---:|
| Data Ingestion | 27 |
| Data Profiling | 93 |
| Centralized Logging | 23 |
| CLI Integration | 43 |
| Atomic Report Publication | 14 |
| Total | 200 |

### Code Coverage

| Module | Coverage |
|---|---:|
| Data Ingestion | 96% |
| Data Profiling | 99% |
| Centralized Logging | 100% |
| CLI Integration | 97% |
| Combined Coverage | 98% |

These results represent the verified Version 0.1.2 test run
on Windows using Python 3.11.9.

### Run All Tests

```bash
python -m pytest -v
```

### Strict Runtime Warning Verification

```bash
python -m pytest -W error::RuntimeWarning -v
```

### Generate Code Coverage

```bash
python -m pytest --cov=main --cov=app.tools.ingestion --cov=app.tools.profiling --cov=app.utils.logger --cov-report=term-missing --cov-report=html --cov-branch
```

The HTML coverage report is generated in the `htmlcov/` directory.

---

## Current Analytics Workflow

```mermaid
flowchart TD
    A[CSV or Excel Dataset] --> B[File Validation]
    B --> C[Data Ingestion Engine]
    C --> D[Pandas DataFrame]
    D --> E[Data Profiling Engine]
    E --> F[Semantic Type Detection]
    E --> G[Statistical Analysis]
    E --> H[Data Quality Analysis]
    F --> I[Structured Dataset Profile]
    G --> I
    H --> I
    I --> J[CLI Output]
    I --> K[JSON Serialization]
    K --> L[Atomic Report Publication]
```

---

## Engineering Principles

- Preserve original datasets.
- Prefer deterministic numerical computation.
- Validate inputs before processing.
- Avoid silent data modification.
- Handle failures explicitly.
- Maintain structured application logs.
- Prevent unintended report overwrites.
- Verify functionality using automated tests.
- Separate analytical computation from future LLM reasoning.

---

## Current Limitations

- CSV and XLSX ingestion only.
- Datasets are processed in memory.
- Semantic type detection is heuristic-based.
- Extreme floating-point values may produce unavailable
  statistical results.
- Atomic report publication requires filesystem hard-link support.
- Logging reliability is designed for single-process,
  multithreaded execution.
- Unexpected process termination may leave temporary files.
- Data cleaning, SQL analytics, LLM integration, and agentic
  orchestration are planned for future versions.

---

## Next Development Milestone

### Version 0.1.3 — Data Cleaning Engine

Planned capabilities:

- Cleaning strategy generation
- Missing value treatment
- Duplicate record handling
- Column name normalization
- Data type correction
- Text standardization
- Outlier detection
- Controlled cleaning operations
- Before-and-after data quality comparison
- Cleaning audit trail
- Original dataset preservation

---

## Author

Jaydeep Kale