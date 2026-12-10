import logging
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

import pytest

from app.utils.logger import (
    get_logger,
    resolve_log_level
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# LOG LEVEL TESTS
# ============================================================

@pytest.mark.parametrize(
    "level, expected",
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("debug", logging.DEBUG),
        (" info ", logging.INFO),
        ("INVALID", logging.INFO),
        ("", logging.INFO)
    ]
)
def test_resolve_log_level(level, expected):

    assert resolve_log_level(level) == expected


# ============================================================
# LOGGER INITIALIZATION TESTS
# ============================================================

def test_logger_instance():

    logger = get_logger(
        f"test.{uuid4()}"
    )

    assert isinstance(
        logger,
        logging.Logger
    )


def test_same_logger_instance():

    name = f"test.{uuid4()}"

    first = get_logger(name)
    second = get_logger(name)

    assert first is second


def test_handler_count():

    logger = get_logger(
        f"test.{uuid4()}"
    )

    assert len(logger.handlers) == 2


def test_duplicate_handler_prevention():

    name = f"test.{uuid4()}"

    for _ in range(20):
        logger = get_logger(name)

    assert len(logger.handlers) == 2


def test_propagation_disabled():

    logger = get_logger(
        f"test.{uuid4()}"
    )

    assert logger.propagate is False


# ============================================================
# SHARED HANDLER TESTS
# ============================================================

def test_shared_console_handler():

    first = get_logger(f"test.{uuid4()}")
    second = get_logger(f"test.{uuid4()}")

    assert first.handlers[0] is second.handlers[0]


def test_shared_file_handler():

    first = get_logger(f"test.{uuid4()}")
    second = get_logger(f"test.{uuid4()}")

    assert first.handlers[1] is second.handlers[1]


def test_rotating_file_handler():

    logger = get_logger(
        f"test.{uuid4()}"
    )

    file_handler = logger.handlers[1]

    assert isinstance(
        file_handler,
        RotatingFileHandler
    )

    assert file_handler.maxBytes == 5 * 1024 * 1024

    assert file_handler.backupCount == 3


# ============================================================
# CONCURRENT LOGGER REQUEST TESTS
# ============================================================

def test_concurrent_logger_requests():

    names = [
        f"test.{uuid4()}"
        for _ in range(50)
    ]

    with ThreadPoolExecutor(
        max_workers=10
    ) as executor:

        loggers = list(
            executor.map(get_logger, names)
        )

    console_handlers = {
        id(logger.handlers[0])
        for logger in loggers
    }

    file_handlers = {
        id(logger.handlers[1])
        for logger in loggers
    }

    assert len(console_handlers) == 1

    assert len(file_handlers) == 1


def test_concurrent_same_logger():

    name = f"test.{uuid4()}"

    with ThreadPoolExecutor(
        max_workers=10
    ) as executor:

        loggers = list(
            executor.map(
                get_logger,
                [name] * 50
            )
        )

    assert len({
        id(logger)
        for logger in loggers
    }) == 1

    assert len(loggers[0].handlers) == 2


# ============================================================
# SUBPROCESS TESTS
# ============================================================

def run_python(code):

    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30
    )


def test_logs_use_stderr():

    code = """
from app.utils.logger import get_logger
logger = get_logger("stream_test")
logger.warning("STDERR_TEST_MESSAGE")
print("STDOUT_TEST_MESSAGE")
"""

    result = run_python(code)

    assert result.returncode == 0

    assert "STDOUT_TEST_MESSAGE" in result.stdout

    assert "STDERR_TEST_MESSAGE" in result.stderr

    assert "STDERR_TEST_MESSAGE" not in result.stdout


def test_log_message_not_duplicated():

    code = """
from app.utils.logger import get_logger

for _ in range(10):
    logger = get_logger("duplicate_test")

logger.warning("UNIQUE_LOG_MESSAGE")
"""

    result = run_python(code)

    assert result.returncode == 0

    assert result.stderr.count(
        "UNIQUE_LOG_MESSAGE"
    ) == 1


# ============================================================
# FILE ROTATION TESTS
# ============================================================

def test_file_rotation(tmp_path):

    log_file = tmp_path / "rotation.log"

    code = f"""
import app.utils.logger as module

from pathlib import Path

module.LOG_DIR = Path({str(tmp_path)!r})
module.LOG_FILE = Path({str(log_file)!r})
module.MAX_LOG_SIZE = 256
module.BACKUP_COUNT = 2

first = module.get_logger("rotation.first")
second = module.get_logger("rotation.second")

for index in range(30):
    first.warning("A" * 100)
    second.warning("B" * 100)

assert first.handlers[1] is second.handlers[1]
"""

    result = run_python(code)

    assert result.returncode == 0, result.stderr

    assert "Logging error" not in result.stderr

    assert log_file.exists()

    assert (
        tmp_path / "rotation.log.1"
    ).exists()

    assert (
        tmp_path / "rotation.log.2"
    ).exists()

    assert not (
        tmp_path / "rotation.log.3"
    ).exists()


# ============================================================
# CONCURRENT INITIALIZATION TEST
# ============================================================

def test_concurrent_initialization(tmp_path):

    log_file = tmp_path / "concurrent.log"

    code = f"""
import app.utils.logger as module

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

module.LOG_DIR = Path({str(tmp_path)!r})
module.LOG_FILE = Path({str(log_file)!r})

names = [f"worker.{{i}}" for i in range(100)]

with ThreadPoolExecutor(max_workers=20) as executor:
    loggers = list(
        executor.map(module.get_logger, names)
    )

assert len({{
    id(logger.handlers[0])
    for logger in loggers
}}) == 1

assert len({{
    id(logger.handlers[1])
    for logger in loggers
}}) == 1

assert all(
    len(logger.handlers) == 2
    for logger in loggers
)
"""

    result = run_python(code)

    assert result.returncode == 0, result.stderr