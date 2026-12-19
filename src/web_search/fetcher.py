"""Fetch and extract content from web pages.

Supports HTML (BeautifulSoup), PDF (PyPDF2), and plain text URLs.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from .models import FetchedPage

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

_TIMEOUT = 30  # seconds


def fetch_page(url: str, max_content_chars: int = 20000) -> FetchedPage:
    """Fetch a URL and extract its content.

    Automatically detects content type and extracts text:
    - **HTML**: Uses BeautifulSoup to extract visible text, skipping
      scripts, styles, and chrome elements.
    - **PDF**: Uses PyPDF2 to extract text from every page.
    - **Plain text**: Returns raw content as-is.

    Args:
        url: The URL to fetch.
        max_content_chars: Maximum characters to return (truncates if exceeded).

    Returns:
        FetchedPage with the extracted content.
    """
    page = FetchedPage(url=url)

    try:
        content_type = _detect_content_type(url)
        lower_url = url.lower()

        if content_type == "pdf" or lower_url.endswith(".pdf"):
            page = _fetch_pdf(url, max_content_chars)
        elif content_type == "html" or lower_url.endswith((".htm", ".html")):
            page = _fetch_html(url, max_content_chars)
        else:
            page = _fetch_html(url, max_content_chars)
            if not page.success:
                page = _fetch_raw(url, max_content_chars)
    except Exception as e:
        logger.warning("Failed to fetch %s: %s", url, e)
        page.success = False
        page.error = str(e)

    if len(page.content) > max_content_chars:
        page.content = (
            page.content[:max_content_chars] + "\n\n... [truncated]"
        )

    return page


def _detect_content_type(url: str) -> str:
    """Detect content type from URL extension.

    Args:
        url: The URL to analyze.

    Returns:
        Content type string: "html", "pdf", or "unknown".
    """
    lower = url.lower().split("?")[0]
    if lower.endswith(".pdf"):
        return "pdf"
    if lower.endswith((".htm", ".html")):
        return "html"
    return "unknown"


def _fetch_html(url: str, max_chars: int) -> FetchedPage:
    """Fetch an HTML page and extract visible text via BeautifulSoup.

    Args:
        url: The HTML URL to fetch.
        max_chars: Maximum content length.

    Returns:
        FetchedPage with extracted text.
    """
    page = FetchedPage(url=url, content_type="html")

    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(url, headers=_HEADERS)
            resp.raise_for_status()
            html = resp.text
    except httpx.HTTPStatusError as e:
        page.success = False
        page.error = f"HTTP {e.response.status_code}: {e.response.reason_phrase}"
        return page
    except Exception as e:
        page.success = False
        page.error = str(e)
        return page

    try:
        soup = BeautifulSoup(html, "html.parser")

        title_tag = soup.find("title")
        if title_tag:
            page.title = title_tag.get_text(strip=True)

        for tag in soup(
            ["script", "style", "nav", "header", "footer", "noscript"]
        ):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        lines = [line for line in text.splitlines() if line.strip()]
        page.content = "\n".join(lines)

        if not page.content.strip():
            page.error = "Page contained no extractable text"
            page.success = False

    except Exception as e:
        page.success = False
        page.error = f"Failed to parse HTML: {e}"

    return page


def _fetch_pdf(url: str, max_chars: int) -> FetchedPage:
    """Fetch a PDF file and extract text from all pages.

    Args:
        url: The PDF URL to fetch.
        max_chars: Maximum content length.

    Returns:
        FetchedPage with extracted PDF text.
    """
    page = FetchedPage(url=url, content_type="pdf")

    try:
        import PyPDF2
    except ImportError:
        page.success = False
        page.error = (
            "PyPDF2 is not installed. Install with: pip install PyPDF2"
        )
        return page

    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(url, headers=_HEADERS)
            resp.raise_for_status()
            pdf_bytes = resp.content
    except httpx.HTTPStatusError as e:
        page.success = False
        page.error = f"HTTP {e.response.status_code}: {e.response.reason_phrase}"
        return page
    except Exception as e:
        page.success = False
        page.error = str(e)
        return page

    try:
        import io

        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text_parts: list[str] = []
        for page_num, pdf_page in enumerate(reader.pages):
            text = pdf_page.extract_text()
            if text:
                text_parts.append(f"--- Page {page_num + 1} ---\n{text}")

        page.content = "\n\n".join(text_parts)
        page.title = f"PDF: {url.split('/')[-1]}"

        if not page.content.strip():
            page.error = (
                "PDF contained no extractable text "
                "(may be scanned/image-based)"
            )
            page.success = False

    except PyPDF2.errors.PdfReadError as e:
        page.success = False
        page.error = f"Invalid or corrupted PDF: {e}"
    except Exception as e:
        page.success = False
        page.error = f"Failed to extract PDF text: {e}"

    return page


def _fetch_raw(url: str, max_chars: int) -> FetchedPage:
    """Fetch raw content as plain text (fallback).

    Args:
        url: The URL to fetch.
        max_chars: Maximum content length.

    Returns:
        FetchedPage with raw text content.
    """
    page = FetchedPage(url=url, content_type="plain_text")

    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            resp = client.get(url, headers=_HEADERS)
            resp.raise_for_status()
            try:
                page.content = resp.text
            except UnicodeDecodeError:
                page.content = resp.content.decode("utf-8", errors="replace")
    except httpx.HTTPStatusError as e:
        page.success = False
        page.error = f"HTTP {e.response.status_code}: {e.response.reason_phrase}"
    except Exception as e:
        page.success = False
        page.error = str(e)

    return page
