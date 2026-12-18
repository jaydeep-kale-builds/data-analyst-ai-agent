from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile

from app.services.dataset_session import DatasetSession

MAX_UPLOAD = 20 * 1024**2
SAMPLE = Path(__file__).resolve().parents[2] / "data/samples/sample_sales.csv"


def load_upload(name, payload):
    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise ValueError("Only CSV and XLSX files are supported.")
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_UPLOAD:
        raise ValueError("Upload must contain 1 byte to 20 MiB.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + suffix)
        path.write_bytes(payload)
        if suffix == ".xlsx":
            try:
                with ZipFile(path) as archive:
                    entries = archive.infolist()
                    if len(entries) > 10000 or sum(e.file_size for e in entries) > 100 * 1024**2:
                        raise ValueError("Excel archive exceeds expansion limits.")
            except BadZipFile as exc:
                raise ValueError("Invalid Excel archive.") from exc
        return DatasetSession.from_file(path)


def replace_dataset(state, candidate, name):
    if type(candidate) is not DatasetSession or candidate.closed:
        raise ValueError("An open dataset session is required.")
    previous = state.get("dataset_session")
    state["dataset_session"] = candidate
    state["dataset_name"] = name
    if previous is not None and previous is not candidate:
        previous.close()


def clear_dataset(state):
    previous = state.pop("dataset_session", None)
    state.pop("dataset_name", None)
    if previous is not None:
        previous.close()
