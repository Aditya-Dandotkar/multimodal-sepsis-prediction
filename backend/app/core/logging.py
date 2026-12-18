import logging

from backend.app.core.config import settings


def configure_logging() -> None:

    logging.basicConfig(
        level=getattr(
            logging,
            settings.LOG_LEVEL.upper(),
            logging.INFO
        ),
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        )
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)