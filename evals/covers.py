"""Marks which acceptance criteria in features.toml a scorer measures."""


def covers(*criteria: str):
    """Do nothing at run time; tools/traceability.py reads the marker from the source."""
    return lambda scorer: scorer
