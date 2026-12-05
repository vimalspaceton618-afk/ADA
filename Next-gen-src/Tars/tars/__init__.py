"""TARS research intelligence kernel.

The package is intentionally dependency-light. Optional scientific and model
backends can be connected through the interfaces in this package later.
"""

from .contracts import ResearchReport, ResearchTask
from .engine import TarsEngine

__all__ = ["ResearchReport", "ResearchTask", "TarsEngine"]

