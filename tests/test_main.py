import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from main import (
    APP_VERSION,
    ProfileExportError,
    export_profile,
    main,
    parse_arguments,
)

from app.tools.profiling import profile_dataset


# ============================================================
# TEST CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MAIN_FILE = BASE_DIR / "main.py"

SAMPLE_DATASET = (
    BASE_DIR / "data" / "samples" / "sample_sales.csv"
)

DIRTY_DATASET = (
    BASE_DIR / "data" / "samples" / "dirty_sales.csv"
)


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def sample_profile():
    """Generate a small deterministic dataset profile."""

    df = pd.DataFrame({
        "Order_ID": [1, 2, 3],
        "Sales": [100, 200, 300],
        "Profit": [10, 20, 30],
    })

    return profile_dataset(df)


@pytest.fixture
def excel_dataset(tmp_path):
    """Create a temporary Excel dataset."""

    file_path = tmp_path / "sales.xlsx"

    df = pd.DataFrame({
        "Order_ID": [1, 2, 3],
        "Sales": [100, 200, 300],
    })

    df.to_excel(
        file_path,
        sheet_name="Sales",
        index=False,
        engine="openpyxl"
    )

    return file_path


# ============================================================
# ARGUMENT PARSER TESTS
# ============================================================

def test_default_arguments():

    args = parse_arguments([])

    assert args.file == SAMPLE_DATASET
    assert args.preview == 5
    assert args.encoding == "utf-8-sig"
    assert args.profile is False
    assert args.profile_json is False
    assert args.export_profile is None


def test_profile_argument():

    args = parse_arguments(["--profile"])

    assert args.profile is True


def test_profile_json_argument():

    args = parse_arguments(["--profile-json"])

    assert args.profile_json is True


def test_export_profile_argument(tmp_path):

    destination = tmp_path / "profile.json"

    args = parse_arguments([
        "--export-profile",
        str(destination)
    ])

    assert args.export_profile == destination


def test_custom_preview():

    args = parse_arguments(["--preview", "3"])

    assert args.preview == 3


def test_sheet_name_argument():

    args = parse_arguments(["--sheet", "Sales"])

    assert args.sheet == "Sales"


def test_sheet_index_argument():

    args = parse_arguments(["--sheet-index", "0"])

    assert args.sheet_index == 0


@pytest.mark.parametrize(
    "arguments",
    [
        ["--preview", "-1"],
        ["--sheet-index", "-1"],
        ["--sheet", "Sales", "--sheet-index", "0"],
        ["--export-profile", "profile.txt"],
        ["--unknown-argument"],
    ]
)
def test_invalid_arguments(arguments):

    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(arguments)

    assert exc_info.value.code == 2


def test_version_argument(capsys):

    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["--version"])

    assert exc_info.value.code == 0
    assert APP_VERSION in capsys.readouterr().out


def test_help_argument(capsys):

    with pytest.raises(SystemExit) as exc_info:
        parse_arguments(["--help"])

    output = capsys.readouterr().out

    assert exc_info.value.code == 0
    assert "--profile" in output
    assert "--profile-json" in output
    assert "--export-profile" in output


# ============================================================
# APPLICATION WORKFLOW TESTS
# ============================================================

def test_default_ingestion(capsys):

    result = main([])

    output = capsys.readouterr().out

    assert result == 0
    assert "DATASET SUMMARY" in output
    assert "DATASET PREVIEW" in output
    assert "DATASET METADATA" in output
    assert "Rows: 10" in output
    assert "Columns: 9" in output
    assert "DATA QUALITY SUMMARY" not in output


def test_disable_preview(capsys):

    result = main(["--preview", "0"])

    output = capsys.readouterr().out

    assert result == 0
    assert "DATASET PREVIEW" not in output


def test_clean_dataset_profile(capsys):

    result = main(["--profile"])

    output = capsys.readouterr().out

    assert result == 0
    assert "DATA QUALITY SUMMARY" in output
    assert "100.00%" in output
    assert "Total warnings: 0" in output


def test_dirty_dataset_profile(capsys):

    result = main([
        "--file",
        str(DIRTY_DATASET),
        "--profile"
    ])

    output = capsys.readouterr().out

    assert result == 0
    assert "81.25%" in output
    assert "18.75%" in output
    assert "Total warnings: 6" in output


def test_profile_json_output(capsys):

    result = main(["--profile-json"])

    output = capsys.readouterr().out

    profile = json.loads(output)

    assert result == 0
    assert profile["dataset_summary"]["rows"] == 10
    assert profile["dataset_summary"]["columns"] == 9
    assert profile["data_quality"]["missing_cells"] == 0
    assert profile["warnings"] == []


def test_dirty_profile_json(capsys):

    result = main([
        "--file",
        str(DIRTY_DATASET),
        "--profile-json"
    ])

    profile = json.loads(capsys.readouterr().out)

    quality = profile["data_quality"]

    assert result == 0
    assert quality["missing_cells"] == 12
    assert quality["duplicate_rows"] == 1
    assert quality["completeness_percentage"] == 81.25
    assert len(profile["warnings"]) == 6


def test_numerical_accuracy(capsys):

    result = main(["--profile-json"])

    profile = json.loads(capsys.readouterr().out)

    columns = {
        column["name"]: column
        for column in profile["columns"]
    }

    assert result == 0
    assert columns["Sales"]["statistics"]["sum"] == 258000
    assert columns["Profit"]["statistics"]["sum"] == 33600
    assert columns["Quantity"]["statistics"]["sum"] == 36

    assert columns["Order_ID"]["semantic_type"] == "identifier"
    assert columns["Order_ID"]["statistics"] is None


def test_excel_sheet_name(excel_dataset, capsys):

    result = main([
        "--file",
        str(excel_dataset),
        "--sheet",
        "Sales",
        "--profile-json"
    ])

    profile = json.loads(capsys.readouterr().out)

    assert result == 0
    assert profile["dataset_summary"]["rows"] == 3
    assert profile["dataset_summary"]["columns"] == 2


def test_excel_sheet_index(excel_dataset, capsys):

    result = main([
        "--file",
        str(excel_dataset),
        "--sheet-index",
        "0",
        "--profile-json"
    ])

    profile = json.loads(capsys.readouterr().out)

    assert result == 0
    assert profile["dataset_summary"]["rows"] == 3


def test_missing_dataset(tmp_path):

    result = main([
        "--file",
        str(tmp_path / "missing.csv"),
        "--profile"
    ])

    assert result == 1


def test_empty_dataset(tmp_path):

    file_path = tmp_path / "empty.csv"
    file_path.touch()

    result = main([
        "--file",
        str(file_path),
        "--profile"
    ])

    assert result == 1


def test_unsupported_dataset(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Unsupported data",
        encoding="utf-8"
    )

    result = main([
        "--file",
        str(file_path)
    ])

    assert result == 1


# ============================================================
# PROFILE EXPORT TESTS
# ============================================================

def test_export_profile(sample_profile, tmp_path):

    destination = tmp_path / "profile.json"

    result = export_profile(
        sample_profile,
        destination,
        SAMPLE_DATASET
    )

    assert result == destination.resolve()
    assert destination.exists()

    exported = json.loads(
        destination.read_text(encoding="utf-8")
    )

    assert exported == sample_profile


def test_export_creates_directories(
    sample_profile,
    tmp_path
):

    destination = (
        tmp_path / "nested" / "reports" / "profile.json"
    )

    export_profile(
        sample_profile,
        destination,
        SAMPLE_DATASET
    )

    assert destination.is_file()


def test_export_prevents_overwrite(
    sample_profile,
    tmp_path
):

    destination = tmp_path / "profile.json"

    destination.write_text(
        '{"original": true}',
        encoding="utf-8"
    )

    original = destination.read_bytes()

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            SAMPLE_DATASET
        )

    assert destination.read_bytes() == original


def test_export_protects_source(
    sample_profile,
    tmp_path
):

    source = tmp_path / "source.json"

    source.write_text(
        '{"original": true}',
        encoding="utf-8"
    )

    original = source.read_bytes()

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            source,
            source
        )

    assert source.read_bytes() == original


def test_export_invalid_extension(
    sample_profile,
    tmp_path
):

    destination = tmp_path / "profile.txt"

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            SAMPLE_DATASET
        )

    assert not destination.exists()


def test_export_rejects_invalid_json(tmp_path):

    destination = tmp_path / "profile.json"

    invalid_profile = {
        "value": float("nan")
    }

    with pytest.raises(ProfileExportError):
        export_profile(
            invalid_profile,
            destination,
            SAMPLE_DATASET
        )

    assert not destination.exists()


def test_cli_profile_export(tmp_path, capsys):

    destination = tmp_path / "profile.json"

    result = main([
        "--profile",
        "--export-profile",
        str(destination)
    ])

    output = capsys.readouterr().out

    assert result == 0
    assert destination.exists()
    assert "PROFILE REPORT EXPORTED" in output


def test_cli_export_only(tmp_path):

    destination = tmp_path / "profile.json"

    result = main([
        "--preview",
        "0",
        "--export-profile",
        str(destination)
    ])

    assert result == 0

    profile = json.loads(
        destination.read_text(encoding="utf-8")
    )

    assert profile["dataset_summary"]["rows"] == 10


def test_json_output_matches_export(tmp_path, capsys):

    destination = tmp_path / "profile.json"

    result = main([
        "--profile-json",
        "--export-profile",
        str(destination)
    ])

    console_profile = json.loads(
        capsys.readouterr().out
    )

    exported_profile = json.loads(
        destination.read_text(encoding="utf-8")
    )

    assert result == 0
    assert console_profile == exported_profile


def test_cli_export_existing_file(tmp_path):

    destination = tmp_path / "profile.json"

    destination.write_text(
        "{}",
        encoding="utf-8"
    )

    result = main([
        "--export-profile",
        str(destination)
    ])

    assert result == 1
    assert destination.read_text(encoding="utf-8") == "{}"


# ============================================================
# EXECUTION EFFICIENCY TESTS
# ============================================================

def test_profiling_not_executed_by_default(monkeypatch):

    def unexpected_profiling(df):
        pytest.fail("Profiling should not execute.")

    monkeypatch.setattr(
        "main.profile_dataset",
        unexpected_profiling
    )

    assert main(["--preview", "0"]) == 0


def test_profiling_executes_only_once(
    monkeypatch,
    tmp_path
):

    calls = []

    def tracked_profiling(df):

        calls.append(1)

        return profile_dataset(df)

    monkeypatch.setattr(
        "main.profile_dataset",
        tracked_profiling
    )

    destination = tmp_path / "profile.json"

    result = main([
        "--profile",
        "--profile-json",
        "--export-profile",
        str(destination)
    ])

    assert result == 0
    assert len(calls) == 1


# ============================================================
# SUBPROCESS INTEGRATION TESTS
# ============================================================

def run_cli(*arguments):

    return subprocess.run(
        [
            sys.executable,
            str(MAIN_FILE),
            *arguments
        ],
        cwd=BASE_DIR,
        capture_output=True,
        timeout=30,
        check=False
    )


def test_subprocess_json_output():

    result = run_cli("--profile-json")

    assert result.returncode == 0

    # Verify that no UTF-8 BOM is present.
    assert not result.stdout.startswith(
        bytes.fromhex("EF BB BF")
    )

    # Verify that stdout contains valid JSON only.
    profile = json.loads(
        result.stdout.decode("utf-8")
    )

    assert profile["dataset_summary"]["rows"] == 10
    assert profile["dataset_summary"]["columns"] == 9


def test_subprocess_logs_not_in_stdout():

    result = run_cli("--profile-json")

    assert result.returncode == 0

    assert b"Dataset ingestion started" not in result.stdout

    # Logging may be suppressed by environment configuration.
    # Regardless, stdout must remain valid JSON.
    json.loads(result.stdout.decode("utf-8"))


def test_subprocess_success_exit_code():

    result = run_cli("--preview", "0")

    assert result.returncode == 0


def test_subprocess_failure_exit_code(tmp_path):

    result = run_cli(
        "--file",
        str(tmp_path / "missing.csv")
    )

    assert result.returncode == 1


def test_subprocess_invalid_argument_exit_code():

    result = run_cli("--preview", "-1")

    assert result.returncode == 2