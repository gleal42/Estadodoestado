"""What the program prints while it works.

Feature: PLN-001
Feature: PLN-002
"""

import logging


def start() -> None:
    """Show this project's messages, but only warnings from the libraries."""
    logging.basicConfig(format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("estadodoestado").setLevel(logging.INFO)
