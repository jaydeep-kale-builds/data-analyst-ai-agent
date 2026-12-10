import logging
import os
import sys

from pathlib import Path
from threading import RLock
from logging.handlers import RotatingFileHandler

from dotenv import load_dotenv


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO"
).strip().upper()

MAX_LOG_SIZE = 5 * 1024 * 1024
BACKUP_COUNT = 3

LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | "
    "%(name)s | %(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ============================================================
# SHARED LOGGING STATE
# ============================================================

_HANDLER_LOCK = RLock()

_SHARED_HANDLERS: tuple[
    logging.Handler, ...
] | None = None


# ============================================================
# LOG LEVEL VALIDATION
# ============================================================

def resolve_log_level(level: str) -> int:
    """
    Convert a logging level name into its numeric value.

    Invalid logging levels fall back to INFO.
    """

    normalized_level = level.strip().upper()

    resolved_level = getattr(
        logging,
        normalized_level,
        None
    )

    if not isinstance(resolved_level, int):
        return logging.INFO

    return resolved_level


# ============================================================
# SHARED HANDLER INITIALIZATION
# ============================================================

def _get_shared_handlers() -> tuple[
    logging.Handler, ...
]:
    """
    Initialize logging handlers once per process.

    All application loggers reuse the same handlers.
    """

    global _SHARED_HANDLERS

    with _HANDLER_LOCK:

        if _SHARED_HANDLERS is not None:
            return _SHARED_HANDLERS

        LOG_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        formatter = logging.Formatter(
            fmt=LOG_FORMAT,
            datefmt=DATE_FORMAT
        )

        # Console logs must use stderr.
        console_handler = logging.StreamHandler(
            sys.stderr
        )

        console_handler.setFormatter(formatter)

        # A single rotating file handler per process.
        file_handler = RotatingFileHandler(
            filename=LOG_FILE,
            maxBytes=MAX_LOG_SIZE,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
            delay=True
        )

        file_handler.setFormatter(formatter)

        _SHARED_HANDLERS = (
            console_handler,
            file_handler
        )

        return _SHARED_HANDLERS


# ============================================================
# PUBLIC LOGGER FACTORY
# ============================================================

def get_logger(name: str) -> logging.Logger:
    """
    Return a configured application logger.

    Features:
        - Shared logging handlers
        - Thread-safe initialization
        - Duplicate handler prevention
        - Automatic file rotation
        - UTF-8 log file encoding
        - Separate stdout and stderr streams
    """

    with _HANDLER_LOCK:

        logger = logging.getLogger(name)

        logger.setLevel(
            resolve_log_level(LOG_LEVEL)
        )

        logger.propagate = False

        handlers = _get_shared_handlers()

        for handler in handlers:

            if handler not in logger.handlers:
                logger.addHandler(handler)

        return logger