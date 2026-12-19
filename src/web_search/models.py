"""Pydantic data models for web search results."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SearchMode(str, Enum):
    """DuckDuckGo search mode for different query types."""

    HEADLINES = "headlines"
    """Recent financial news headlines (uses DuckDuckGo News engine)."""

    ANALYSIS = "analysis"
    """Financial analysis, commentary, deep dives."""

    INVESTOR_COMMS = "investor_comms"
    """Investor presentations, earnings materials, PDFs, slide decks."""


class SearchHit(BaseModel):
    """A single search result hit from DuckDuckGo."""

    title: str = Field(description="Result title / headline")
    url: str = Field(description="Canonical URL of the result")
    body: str = Field(
        default="",
        description="Snippet or description text from the search engine",
    )
    source: str = Field(
        default="",
        description="Publisher or source name",
    )
    published_date: Optional[str] = Field(
        default=None,
        description="Publication date (when available, news only)",
    )
    category: str = Field(
        default="article",
        description="Content category: news, analysis, pdf, presentation",
    )


class SearchResponse(BaseModel):
    """Aggregated response from a web search."""

    query: str = Field(description="The search query that was executed")
    mode: SearchMode = Field(description="Search mode used")
    hits: list[SearchHit] = Field(
        default_factory=list,
        description="List of result hits",
    )
    total_hits: int = Field(
        default=0,
        description="Total number of hits returned",
    )


class FetchedPage(BaseModel):
    """Content fetched from a single URL."""

    url: str = Field(description="The URL that was fetched")
    content: str = Field(
        default="",
        description="Extracted text content from the page",
    )
    content_type: str = Field(
        default="html",
        description="Content type: html, pdf, plain_text, or unknown",
    )
    title: str = Field(
        default="",
        description="Page title (for HTML pages)",
    )
    success: bool = Field(
        default=True,
        description="Whether the fetch was successful",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if fetch failed",
    )
