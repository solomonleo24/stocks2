"""Screener protocol and registry.

A screener is a single module under ``src/screening/screeners/`` that defines:

- ``NAME: str`` — unique screener identifier (used by the CLI ``--screener`` flag)
- ``screen(candidates: list[Candidate], **options) -> list[ScreenResult]``

The registry auto-discovers screener modules at import time. Adding a new
screener means dropping one file into ``screeners/`` — no CLI or workflow
changes required.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import pkgutil
from types import ModuleType
from typing import Optional, Protocol, runtime_checkable

from .models import Candidate, ScreenResult

logger = logging.getLogger(__name__)


@runtime_checkable
class Screener(Protocol):
    """Contract every screener module must satisfy."""

    @property
    def name(self) -> str:
        """Unique screener name."""
        ...

    def screen(self, candidates: list[Candidate], **options: object) -> list[ScreenResult]:
        """Run the screener over candidates and return ranked results."""
        ...


def _discover_screener_modules() -> dict[str, ModuleType]:
    """Import every module in the screeners package that defines NAME + screen.

    Returns:
        Mapping of screener name to module.
    """
    from . import screeners as screeners_pkg

    registry: dict[str, ModuleType] = {}
    for module_info in pkgutil.iter_modules(screeners_pkg.__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{screeners_pkg.__name__}.{module_info.name}")
        name = getattr(module, "NAME", None)
        if name is None or not hasattr(module, "screen"):
            continue
        if name in registry:
            logger.warning("Duplicate screener name %r — keeping first module", name)
            continue
        registry[name] = module
    return registry


def get_screener(name: str) -> ModuleType:
    """Look up a screener module by name.

    Args:
        name: Screener identifier (module NAME).

    Returns:
        The screener module.

    Raises:
        KeyError: If no screener with that name is registered.
    """
    registry = _discover_screener_modules()
    if name not in registry:
        raise KeyError(
            f"Unknown screener {name!r}. Available: {sorted(registry)}"
        )
    return registry[name]


def list_screeners() -> dict[str, ModuleType]:
    """Return all registered screeners, keyed by name."""
    return _discover_screener_modules()


def run_screener(name: str, candidates: list[Candidate], **options: object) -> list[ScreenResult]:
    """Run a registered screener by name.

    Options are filtered to the fields of the screener module's
    ``OptionsClass`` dataclass (when declared), so CLI-level options that
    only apply to some screeners (e.g. ``lookback``) don't blow up others.

    Args:
        name: Screener identifier.
        candidates: Candidates to screen.
        **options: Screener-specific options (e.g. lookback, min_price).

    Returns:
        Ranked list of ScreenResults (passers first, by rank key descending).
    """
    module = get_screener(name)
    options_class = getattr(module, "OptionsClass", None)
    if options_class is not None and dataclasses.is_dataclass(options_class):
        declared = {f.name for f in dataclasses.fields(options_class)}
        options = {k: v for k, v in options.items() if k in declared}
    return module.screen(candidates, **options)