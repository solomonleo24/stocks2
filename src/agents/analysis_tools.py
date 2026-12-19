"""[DEPRECATED] LangChain tools for LLM read/write access to analysis data objects.

This module is no longer used. The synthesize_recommendation node now
uses JSON output instead of tool calling. Keep for reference only.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

logger.warning(
    "analysis_tools is deprecated - the analysis nodes now use JSON output instead of tool calling",
)


# ---------------------------------------------------------------------------
# Tool definitions (kept for reference)
# ---------------------------------------------------------------------------

def bind_tools(
    fundamental: Any,
    valuation: Any,
    synthesis: Any,
) -> list:
    """Deprecated: binding tools is no longer needed."""
    raise NotImplementedError("This module is deprecated - use JSON output instead")
