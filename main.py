import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from app.tools.ingestion import (
    DataIngestionError,
    load_dataset,
    get_dataset_metadata,
)

from app.tools.profiling import (
    DataProfilingError,
    profile_dataset,
)

from app.utils.logger import get_logger


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

APP_NAME = "Data Analyst AI Agent"
APP_VERSION = "0.1.2"

DEFAULT_DATASET = (
    BASE_DIR
    / "data"
    / "samples"
    / "sample_sales.csv"
)

logger = get_logger(__name__)


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class ProfileExportError(Exception):
    """Raised when a profiling report cannot be exported."""


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments(
    argv: list[str] | None = None
) -> argparse.Namespace:
    """Parse and validate command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Data Analyst AI Agent - "
            "Dataset Ingestion and Profiling Engine"
        )
    )

    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to a CSV or XLSX dataset."
    )

    parser.add_argument(
        "--encoding",
        type=str,
        default="utf-8-sig",
        help="Character encoding for CSV files."
    )

    sheet_group = parser.add_mutually_exclusive_group()

    sheet_group.add_argument(
        "--sheet",
        type=str,
        help="Excel worksheet name."
    )

    sheet_group.add_argument(
        "--sheet-index",
        type=int,
        help="Zero-based Excel worksheet index."
    )

    parser.add_argument(
        "--preview",
        type=int,
        default=5,
        help="Number of dataset rows to display."
    )

    parser.add_argument(
        "--profile",
        action="store_true",
        help="Generate a human-readable dataset profile."
    )

    parser.add_argument(
        "--profile-json",
        action="store_true",
        help="Display the complete dataset profile as JSON."
    )

    parser.add_argument(
        "--export-profile",
        type=Path,
        metavar="PATH",
        help="Export the dataset profile to a JSON file."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}"
    )

    args = parser.parse_args(argv)

    if args.preview < 0:
        parser.error(
            "--preview cannot be negative."
        )

    if (
        args.sheet_index is not None
        and args.sheet_index < 0
    ):
        parser.error(
            "--sheet-index cannot be negative."
        )

    if (
        args.export_profile is not None
        and args.export_profile.suffix.lower() != ".json"
    ):
        parser.error(
            "--export-profile must use a .json extension."
        )

    return args


# ============================================================
# APPLICATION DISPLAY FUNCTIONS
# ============================================================

def print_header() -> None:
    """Display application information."""

    print("\n" + "=" * 60)
    print(f"{APP_NAME} | Version {APP_VERSION}")
    print("=" * 60)


def print_dataset_summary(
    file_path: Path,
    metadata: dict[str, Any]
) -> None:
    """Display basic dataset information."""

    print("\nDATASET SUMMARY")
    print("-" * 60)

    print(f"File: {file_path.name}")
    print(f"Rows: {metadata['rows']}")
    print(f"Columns: {metadata['columns']}")

    memory_kib = (
        metadata["memory_usage_bytes"] / 1024
    )

    print(
        f"Estimated memory usage: "
        f"{memory_kib:.2f} KiB"
    )


def print_metadata(
    metadata: dict[str, Any]
) -> None:
    """Display dataset metadata as JSON."""

    print("\nDATASET METADATA")
    print("-" * 60)

    print(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )
    )


def print_profile_summary(
    profile: dict[str, Any]
) -> None:
    """Display a human-readable dataset profile."""

    summary = profile["dataset_summary"]
    quality = profile["data_quality"]
    columns = profile["columns"]
    warnings = profile["warnings"]

    print("\nDATA QUALITY SUMMARY")
    print("-" * 60)

    print(
        f"{'Total cells:':32}"
        f"{summary['total_cells']:,}"
    )

    print(
        f"{'Completeness:':32}"
        f"{quality['completeness_percentage']:.2f}%"
    )

    print(
        f"{'Missing cells:':32}"
        f"{quality['missing_cells']:,}"
    )

    print(
        f"{'Missing percentage:':32}"
        f"{quality['missing_percentage']:.2f}%"
    )

    print(
        f"{'Duplicate rows:':32}"
        f"{quality['duplicate_rows']:,}"
    )

    print(
        f"{'Duplicate percentage:':32}"
        f"{quality['duplicate_percentage']:.2f}%"
    )

    print(
        f"{'Columns with missing values:':32}"
        f"{quality['columns_with_missing_values']}"
    )

    print(
        f"{'Constant columns:':32}"
        f"{quality['constant_columns']}"
    )

    print(
        f"{'Entirely missing columns:':32}"
        f"{quality['all_missing_columns']}"
    )

    # Semantic type distribution
    print("\nSEMANTIC TYPE DISTRIBUTION")
    print("-" * 60)

    for semantic_type, count in sorted(
        profile["semantic_type_counts"].items()
    ):
        print(
            f"{semantic_type.capitalize():25}"
            f"{count}"
        )

    # Column-level profile
    print("\nCOLUMN PROFILE")
    print("-" * 80)

    name_width = max(
        len("Column"),
        max(len(column["name"]) for column in columns)
    )

    print(
        f"{'Column':<{name_width}}  "
        f"{'Physical Type':<18}"
        f"{'Semantic Type':<16}"
        f"{'Missing':>10}"
        f"{'Unique':>10}"
    )

    print("-" * (name_width + 56))

    for column in columns:
        print(
            f"{column['name']:<{name_width}}  "
            f"{column['physical_type']:<18}"
            f"{column['semantic_type']:<16}"
            f"{column['missing_count']:>10}"
            f"{column['unique_count']:>10}"
        )

    # Data quality warnings
    print("\nDATA QUALITY WARNINGS")
    print("-" * 60)

    if not warnings:
        print("No data quality warnings detected.")

    else:
        for warning in warnings:
            severity = warning["severity"].upper()

            print(
                f"[{severity}] "
                f"{warning['message']}"
            )

    print(f"\nTotal warnings: {len(warnings)}")
    print("=" * 60)


# ============================================================
# JSON REPORT EXPORT
# ============================================================


def export_profile(
    profile: dict[str, Any],
    output_path: Path,
    source_path: Path
) -> Path:
    """
    Publish a complete JSON profile without overwriting
    an existing report or the original dataset.

    Atomic publication requires filesystem support
    for hard links.
    """

    temporary_path: Path | None = None

    try:
        destination = Path(
            output_path
        ).expanduser().resolve()

        source = Path(
            source_path
        ).expanduser().resolve()

        # Protect the original dataset.
        if destination == source:
            raise ProfileExportError(
                "The report cannot overwrite "
                "the original dataset."
            )

        # Validate the report format.
        if destination.suffix.lower() != ".json":
            raise ProfileExportError(
                "Profile reports must use "
                "a .json extension."
            )

        # Serialize before performing file operations.
        serialized_profile = json.dumps(
            profile,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

        # Create the destination directory.
        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create a temporary file in the same directory.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False
        ) as report_file:

            temporary_path = Path(
                report_file.name
            )

            report_file.write(
                serialized_profile + "\n"
            )

            # Flush Python's internal file buffer.
            report_file.flush()

            # Request synchronization to storage.
            os.fsync(report_file.fileno())

        # Atomically publish without overwriting.
        os.link(
            temporary_path,
            destination
        )

        logger.info(
            "Dataset profile exported successfully"
        )

        return destination

    except FileExistsError as exc:

        raise ProfileExportError(
            "The report already exists. "
            "Choose a different output filename."
        ) from exc

    except (OSError, ValueError, TypeError) as exc:

        raise ProfileExportError(
            "Unable to export the dataset profile."
        ) from exc

    finally:

        # Clean up the temporary file after either
        # successful publication or failure.
        if temporary_path is not None:

            try:
                temporary_path.unlink(
                    missing_ok=True
                )

            except OSError:
                logger.warning(
                    "Unable to remove temporary "
                    "profile report file."
                )


# ============================================================
# MAIN APPLICATION WORKFLOW
# ============================================================

def main(
    argv: list[str] | None = None
) -> int:
    """
    Execute the ingestion and profiling workflow.

    Returns:
        0: Successful execution.
        1: Application failure.

    Invalid CLI arguments produce exit code 2
    through argparse.
    """

    args = parse_arguments(argv)

    logger.info(
        "%s v%s started",
        APP_NAME,
        APP_VERSION
    )

    try:
        # Determine the requested Excel worksheet
        sheet_name: str | int = 0

        if args.sheet is not None:
            sheet_name = args.sheet

        elif args.sheet_index is not None:
            sheet_name = args.sheet_index

        # Load the dataset only once
        df = load_dataset(
            args.file,
            encoding=args.encoding,
            sheet_name=sheet_name
        )

        # Determine whether profiling is required
        profiling_requested = (
            args.profile
            or args.profile_json
            or args.export_profile is not None
        )

        profile = None

        # Generate the profile only once
        if profiling_requested:
            profile = profile_dataset(df)

        # Export the profile when requested
        exported_path = None

        if args.export_profile is not None:

            exported_path = export_profile(
                profile=profile,
                output_path=args.export_profile,
                source_path=args.file
            )

        # JSON mode produces only JSON on stdout
        if args.profile_json:

            print(
                json.dumps(
                    profile,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False
                )
            )

        else:
            # Preserve existing ingestion functionality
            metadata = get_dataset_metadata(df)

            print_header()

            print_dataset_summary(
                args.file,
                metadata
            )

            # Display dataset preview
            if args.preview > 0:

                print("\nDATASET PREVIEW")
                print("-" * 60)

                print(
                    df.head(args.preview).to_string(
                        index=False
                    )
                )

            # Display metadata
            print_metadata(metadata)

            # Display human-readable profile
            if args.profile:
                print_profile_summary(profile)

            # Display report location
            if exported_path is not None:

                print("\nPROFILE REPORT EXPORTED")
                print("-" * 60)
                print(f"Report: {exported_path}")

        logger.info(
            "Application completed successfully"
        )

        return 0

    except (
        FileNotFoundError,
        DataIngestionError,
        DataProfilingError,
        ProfileExportError
    ) as exc:

        logger.error(
            "Application failed: %s",
            exc
        )

        return 1

    except Exception:

        logger.exception(
            "Unexpected application failure"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())