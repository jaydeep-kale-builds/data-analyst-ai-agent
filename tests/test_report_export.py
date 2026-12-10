
"""
Automated reliability tests for atomic JSON report publication.

Tests cover:
- Successful publication
- JSON integrity
- Temporary file cleanup
- Simulated filesystem failures
- Concurrent export requests
- Source dataset protection
"""

import errno
import json
import os

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

import main as main_module

from main import (
    ProfileExportError,
    export_profile
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def source_file(tmp_path):
    """Create an isolated source dataset."""

    source = tmp_path / "sales.csv"

    source.write_text(
        "Product,Sales\nLaptop,50000\n",
        encoding="utf-8"
    )

    return source


@pytest.fixture
def sample_profile():
    """Provide a deterministic sample profile."""

    return {
        "dataset_summary": {
            "rows": 1,
            "columns": 2
        },
        "statistics": {
            "total_sales": 50000
        },
        "warnings": []
    }


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def assert_no_temporary_files(directory):
    """Verify that no unpublished reports remain."""

    temporary_files = list(
        directory.rglob("*.tmp")
    )

    assert temporary_files == []


# ============================================================
# SUCCESSFUL PUBLICATION TESTS
# ============================================================

def test_atomic_report_creation(
    tmp_path,
    source_file,
    sample_profile
):
    destination = tmp_path / "profile.json"

    result = export_profile(
        profile=sample_profile,
        output_path=destination,
        source_path=source_file
    )

    assert result == destination.resolve()
    assert destination.is_file()

    assert_no_temporary_files(tmp_path)


def test_atomic_json_content_integrity(
    tmp_path,
    source_file,
    sample_profile
):
    destination = tmp_path / "profile.json"

    export_profile(
        sample_profile,
        destination,
        source_file
    )

    exported_profile = json.loads(
        destination.read_text(
            encoding="utf-8"
        )
    )

    assert exported_profile == sample_profile


def test_atomic_unicode_content(
    tmp_path,
    source_file
):
    destination = tmp_path / "unicode.json"

    profile = {
        "city": "मुंबई",
        "product": "पुरणपोळी",
        "currency": "₹",
        "sales": 50000
    }

    export_profile(
        profile,
        destination,
        source_file
    )

    raw_content = destination.read_text(
        encoding="utf-8"
    )

    assert "मुंबई" in raw_content
    assert "₹" in raw_content
    assert json.loads(raw_content) == profile

    assert_no_temporary_files(tmp_path)


def test_atomic_nested_directory_creation(
    tmp_path,
    source_file,
    sample_profile
):
    destination = (
        tmp_path
        / "reports"
        / "nested"
        / "profile.json"
    )

    export_profile(
        sample_profile,
        destination,
        source_file
    )

    assert destination.exists()

    assert_no_temporary_files(tmp_path)


# ============================================================
# OVERWRITE AND SOURCE PROTECTION
# ============================================================

def test_atomic_existing_report_preserved(
    tmp_path,
    source_file,
    sample_profile
):
    destination = tmp_path / "profile.json"

    original_content = b'{"original": true}\n'

    destination.write_bytes(
        original_content
    )

    with pytest.raises(
        ProfileExportError,
        match="already exists"
    ):
        export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert (
        destination.read_bytes()
        == original_content
    )

    assert_no_temporary_files(tmp_path)


def test_atomic_source_dataset_preserved(
    tmp_path,
    source_file,
    sample_profile
):
    original_content = source_file.read_bytes()

    destination = tmp_path / "profile.json"

    export_profile(
        sample_profile,
        destination,
        source_file
    )

    assert (
        source_file.read_bytes()
        == original_content
    )


def test_atomic_invalid_json_rejected(
    tmp_path,
    source_file
):
    destination = tmp_path / "invalid.json"

    profile = {
        "sales": float("nan")
    }

    with pytest.raises(ProfileExportError):
        export_profile(
            profile,
            destination,
            source_file
        )

    assert not destination.exists()

    assert_no_temporary_files(tmp_path)


# ============================================================
# FAULT INJECTION TESTS
# ============================================================

def test_atomic_partial_write_failure(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    real_factory = (
        main_module.tempfile.NamedTemporaryFile
    )

    class FailingWriter:
        """Simulate failure after a partial write."""

        def __init__(self, file):
            self.file = file

        @property
        def name(self):
            return self.file.name

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def write(self, content):
            self.file.write(content[:10])
            self.file.flush()

            raise OSError(
                errno.ENOSPC,
                "Simulated disk full"
            )

    def failing_factory(*args, **kwargs):
        return FailingWriter(
            real_factory(*args, **kwargs)
        )

    monkeypatch.setattr(
        main_module.tempfile,
        "NamedTemporaryFile",
        failing_factory
    )

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert not destination.exists()

    assert_no_temporary_files(tmp_path)


def test_atomic_fsync_failure(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    def failing_fsync(file_descriptor):
        raise OSError(
            errno.EIO,
            "Simulated synchronization failure"
        )

    monkeypatch.setattr(
        main_module.os,
        "fsync",
        failing_fsync
    )

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert not destination.exists()

    assert_no_temporary_files(tmp_path)


def test_atomic_publication_failure(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    def failing_link(source, target):
        raise PermissionError(
            errno.EACCES,
            "Simulated permission denied"
        )

    monkeypatch.setattr(
        main_module.os,
        "link",
        failing_link
    )

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert not destination.exists()

    assert_no_temporary_files(tmp_path)


def test_atomic_unsupported_filesystem(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    def unsupported_link(source, target):
        raise OSError(
            errno.ENOTSUP,
            "Hard links not supported"
        )

    monkeypatch.setattr(
        main_module.os,
        "link",
        unsupported_link
    )

    with pytest.raises(ProfileExportError):
        export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert not destination.exists()

    assert_no_temporary_files(tmp_path)


# ============================================================
# CONCURRENCY AND ATOMIC VISIBILITY
# ============================================================

def test_report_complete_before_publication(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    real_link = os.link

    def inspect_then_publish(source, target):

        assert not Path(target).exists()

        temporary_content = json.loads(
            Path(source).read_text(
                encoding="utf-8"
            )
        )

        assert temporary_content == sample_profile

        real_link(source, target)

    monkeypatch.setattr(
        main_module.os,
        "link",
        inspect_then_publish
    )

    export_profile(
        sample_profile,
        destination,
        source_file
    )

    assert destination.exists()

    assert_no_temporary_files(tmp_path)


def test_concurrent_report_publication(
    tmp_path,
    source_file
):
    destination = tmp_path / "shared.json"

    worker_count = 8

    barrier = Barrier(worker_count)

    def export_worker(worker_id):

        profile = {
            "worker_id": worker_id,
            "sales": worker_id * 1000
        }

        barrier.wait(timeout=15)

        try:
            export_profile(
                profile,
                destination,
                source_file
            )

            return worker_id, True

        except ProfileExportError as exc:

            assert "already exists" in str(exc)

            return worker_id, False

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:

        results = list(
            executor.map(
                export_worker,
                range(worker_count)
            )
        )

    successful_workers = [
        worker_id
        for worker_id, success in results
        if success
    ]

    failed_workers = [
        worker_id
        for worker_id, success in results
        if not success
    ]

    assert len(successful_workers) == 1

    assert len(failed_workers) == 7

    published_profile = json.loads(
        destination.read_text(
            encoding="utf-8"
        )
    )

    winner = successful_workers[0]

    assert published_profile == {
        "worker_id": winner,
        "sales": winner * 1000
    }

    assert_no_temporary_files(tmp_path)


# ============================================================
# CLEANUP FAILURE TEST
# ============================================================

def test_cleanup_failure_preserves_report(
    tmp_path,
    source_file,
    sample_profile,
    monkeypatch
):
    destination = tmp_path / "profile.json"

    real_unlink = Path.unlink

    warning_messages = []

    def failing_unlink(path, *args, **kwargs):

        if path.suffix == ".tmp":

            raise PermissionError(
                "Simulated cleanup failure"
            )

        return real_unlink(
            path,
            *args,
            **kwargs
        )

    def capture_warning(message, *args, **kwargs):
        warning_messages.append(str(message))

    with monkeypatch.context() as patch:

        patch.setattr(
            Path,
            "unlink",
            failing_unlink
        )

        patch.setattr(
            main_module.logger,
            "warning",
            capture_warning
        )

        result = export_profile(
            sample_profile,
            destination,
            source_file
        )

    assert result == destination.resolve()

    assert destination.exists()

    assert json.loads(
        destination.read_text(
            encoding="utf-8"
        )
    ) == sample_profile

    assert any(
        "Unable to remove temporary" in message
        for message in warning_messages
    )

    temporary_files = list(
        tmp_path.glob("*.tmp")
    )

    assert len(temporary_files) == 1

    # Remove the simulated leftover file after
    # restoring normal filesystem behaviour.

    for temporary_file in temporary_files:
        temporary_file.unlink()

    assert_no_temporary_files(tmp_path)
