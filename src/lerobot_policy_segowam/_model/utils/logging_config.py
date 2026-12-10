"""Use the application's logging configuration without changing global state."""

import logging


def get_logger(name=__name__):
    return logging.getLogger(name)
