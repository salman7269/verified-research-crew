"""Verified multi-agent literature research.

CrewAI reports usage telemetry to its vendor by default. Research questions are sensitive,
so this package opts out on import unless you have already set the variables yourself. To
allow telemetry, export ``CREWAI_TELEMETRY_OPT_OUT=false`` before importing.
"""

from __future__ import annotations

import os

for _variable, _value in (("CREWAI_TELEMETRY_OPT_OUT", "true"), ("OTEL_SDK_DISABLED", "true")):
    os.environ.setdefault(_variable, _value)

__all__ = ["__version__"]
__version__ = "1.0.0"
