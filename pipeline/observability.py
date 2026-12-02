"""Stand-in for the team's observability module (it was never committed to the repo).

pipeline/readability.py does:
    from .observability import configure_cloud_observability
    configure_cloud_observability()
This version does nothing, so the Readability agent imports and runs without any cloud
tracing. If the real module turns up, replace this file with it.
"""


def configure_cloud_observability() -> None:
    """No-op: cloud tracing is not configured."""
    return None
