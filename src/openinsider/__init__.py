"""OpenInsider scraper — fetch recent insider purchases from openinsider.com.

OpenInsider serves static HTML, so this module uses plain httpx + BeautifulSoup
(no browser needed). See .agents/plans/openinsider_scraper_plan.md.
"""

from .models import InsiderTrade, parse_trade
from .scraper import fetch_latest_purchases, fetch_trades

__all__ = [
    "InsiderTrade",
    "parse_trade",
    "fetch_trades",
    "fetch_latest_purchases",
]