import argparse
import json
from pathlib import Path

from app.tools.ingestion import (
    DataIngestionError,
    load_dataset,
    get_dataset_metadata,
)

from app.utils.logger import get_logger


# Application configuration
BASE_DIR = Path(__file__).resolve().parent

APP_NAME = "Data Analyst AI Agent"
APP_VERSION = "0.1.1"

DEFAULT_DATASET = (
    BASE_DIR
    / "data"
    / "samples"
    / "sample_sales.csv"
)

logger = get_logger(__name__)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Data Analyst AI Agent - "
            "Dataset Ingestion Engine"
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
        "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}"
    )

    args = parser.parse_args()

    if args.preview < 0:
        parser.error("--preview cannot be negative.")

    if (
        args.sheet_index is not None
        and args.sheet_index < 0
    ):
        parser.error("--sheet-index cannot be negative.")

    return args


def main() -> int:
    """
    Execute the dataset ingestion workflow.

    Returns:
        0: Successful execution.
        1: Application failure.
    """

    args = parse_arguments()

    logger.info(
        "%s v%s started",
        APP_NAME,
        APP_VERSION
    )

    try:
        sheet_name: str | int = 0

        if args.sheet is not None:
            sheet_name = args.sheet

        elif args.sheet_index is not None:
            sheet_name = args.sheet_index

        # Load the dataset
        df = load_dataset(
            args.file,
            encoding=args.encoding,
            sheet_name=sheet_name
        )

        # Extract dataset metadata
        metadata = get_dataset_metadata(df)

        # Display application information
        print("\n" + "=" * 60)
        print(f"{APP_NAME} | Version {APP_VERSION}")
        print("=" * 60)

        print("\nDATASET SUMMARY")
        print("-" * 60)

        print(f"File: {args.file.name}")
        print(f"Rows: {metadata['rows']}")
        print(f"Columns: {metadata['columns']}")

        memory_kib = (
            metadata["memory_usage_bytes"] / 1024
        )

        print(
            f"Estimated memory usage: "
            f"{memory_kib:.2f} KiB"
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
        print("\nDATASET METADATA")
        print("-" * 60)

        print(
            json.dumps(
                metadata,
                indent=4,
                ensure_ascii=False
            )
        )

        logger.info(
            "Application completed successfully"
        )

        return 0

    except (FileNotFoundError, DataIngestionError) as exc:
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