"""Tests for the news SQLite cache, as-of get_company_news, and backfill CLI."""

from datetime import date, datetime, timedelta, timezone

import pytest

from src.finnhub_news import storage, tools


def _article(headline: str, dt: datetime, source: str = "Src") -> tools.FinnhubNews:
    return tools.FinnhubNews(
        headline=headline,
        source=source,
        summary=f"summary of {headline}",
        url=f"https://example.com/{hash(headline) % 1000}",
        category="top news",
        datetime=int(dt.timestamp()),
        datetime_iso=dt.isoformat(),
    )


@pytest.fixture
def news_db(tmp_path):
    return str(tmp_path / "news.db")


class TestCacheArticles:
    def test_roundtrip_window_query(self, news_db):
        t0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        articles = [
            _article("AAPL beats", t0),
            _article("AAPL misses", t0 + timedelta(days=1)),
        ]
        stored = storage.cache_articles("AAPL", articles, db_path=news_db)
        assert stored == 2

        result = storage.get_cached_company_news(
            "AAPL", t0 - timedelta(days=1), t0 + timedelta(days=2),
            db_path=news_db,
        )
        assert result is not None
        assert len(result.articles) == 2
        # Newest first.
        assert result.articles[0].headline == "AAPL misses"

    def test_idempotent_dedupe(self, news_db):
        t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        articles = [_article("dup", t0)]
        assert storage.cache_articles("AAPL", articles, db_path=news_db) == 1
        assert storage.cache_articles("AAPL", articles, db_path=news_db) == 0

    def test_undated_articles_skipped(self, news_db):
        a = tools.FinnhubNews(headline="no timestamp", source="")
        assert storage.cache_articles("AAPL", [a], db_path=news_db) == 0

    def test_empty_window_is_miss(self, news_db):
        result = storage.get_cached_company_news(
            "AAPL",
            datetime(2026, 1, 1, tzinfo=timezone.utc),
            datetime(2026, 1, 31, tzinfo=timezone.utc),
            db_path=news_db,
        )
        assert result is None

    def test_window_boundary_exclusions(self, news_db):
        t_mid = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
        storage.cache_articles("AAPL", [_article("mid", t_mid)], db_path=news_db)

        # Window ending before the article → miss.
        assert storage.get_cached_company_news(
            "AAPL",
            datetime(2026, 6, 1, tzinfo=timezone.utc),
            datetime(2026, 6, 10, tzinfo=timezone.utc),
            db_path=news_db,
        ) is None
        # Window containing it → hit.
        assert storage.get_cached_company_news(
            "AAPL",
            datetime(2026, 6, 1, tzinfo=timezone.utc),
            datetime(2026, 6, 30, tzinfo=timezone.utc),
            db_path=news_db,
        ) is not None

    def test_ticker_isolation(self, news_db):
        t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        storage.cache_articles("AAPL", [_article("aapl", t0)], db_path=news_db)
        assert storage.get_cached_company_news(
            "MSFT", t0 - timedelta(days=1), t0 + timedelta(days=1),
            db_path=news_db,
        ) is None


class TestGetCachedNewsAsResult:
    def test_window_derived_from_as_of(self, news_db):
        as_of = "2026-06-30"
        t_in = datetime(2026, 6, 28, tzinfo=timezone.utc)
        storage.cache_articles("AAPL", [_article("in window", t_in)], db_path=news_db)

        result = storage.get_cached_news_as_result("AAPL", days=7, as_of=as_of, db_path=news_db)
        assert result is not None
        assert result.articles[0].headline == "in window"

        # Older as_of window misses.
        assert storage.get_cached_news_as_result(
            "AAPL", days=7, as_of="2026-01-15", db_path=news_db,
        ) is None


class TestCoverage:
    def test_coverage_summary(self, news_db):
        storage.cache_articles(
            "AAPL",
            [
                _article("old", datetime(2026, 1, 1, tzinfo=timezone.utc)),
                _article("new", datetime(2026, 12, 1, tzinfo=timezone.utc)),
            ],
            db_path=news_db,
        )
        coverage = storage.cache_coverage(db_path=news_db)
        assert coverage["AAPL"][0].startswith("2026-01-01")
        assert coverage["AAPL"][1].startswith("2026-12-01")

    def test_missing_db(self, tmp_path):
        assert storage.cache_coverage(db_path=str(tmp_path / "x.db")) == {}


class TestGetCompanyNewsAsOf:
    """get_company_news(ticker, days, as_of) serves from cache when populated."""

    def test_cache_hit_no_live_fetch(self, news_db, monkeypatch):
        as_of = "2026-06-30"
        t_in = datetime(2026, 6, 28, tzinfo=timezone.utc)
        storage.cache_articles("AAPL", [_article("cached", t_in)], db_path=news_db)

        called = []

        def boom(*a, **k):
            called.append(a)
            raise AssertionError("must not fetch live on cache hit")

        monkeypatch.setattr(tools, "fetch_company_news_range", boom)
        news = tools.get_company_news("AAPL", days=7, as_of=as_of, db_path=news_db)
        assert not called
        assert [a.headline for a in news.articles] == ["cached"]

    def test_cache_miss_writes_through(self, news_db, monkeypatch):
        t_in = datetime(2026, 6, 28, tzinfo=timezone.utc)
        fetched = tools.FinnhubCompanyNews(
            ticker="AAPL",
            articles=[_article("live", t_in)],
        )
        monkeypatch.setattr(
            tools, "fetch_company_news_range",
            lambda *a, **k: fetched,
        )
        news = tools.get_company_news("AAPL", days=7, as_of="2026-06-30", db_path=news_db)
        assert [a.headline for a in news.articles] == ["live"]

        # Second identical call is now a cache hit.
        def boom(*a, **k):
            raise AssertionError("second call should hit cache")

        monkeypatch.setattr(tools, "fetch_company_news_range", boom)
        news2 = tools.get_company_news("AAPL", days=7, as_of="2026-06-30", db_path=news_db)
        assert [a.headline for a in news2.articles] == ["live"]

    def test_no_api_key_returns_empty_gracefully(self, news_db, monkeypatch):
        monkeypatch.setattr(tools, "_get_finnhub_client", lambda: None)
        news = tools.get_company_news("AAPL", days=5, as_of="2026-06-30", db_path=news_db)
        assert news.articles == []


class TestBackfillNewsRange:
    def test_chunking_stores_all(self, news_db, monkeypatch):
        import src.finnhub_news.cli_backfill as cb

        monkeypatch.setattr(cb, "CHUNK_PACING_SECONDS", 0)
        calls = []

        def fake_fetch(ticker, start, end, max_results=50):
            calls.append((start, end))
            day = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return tools.FinnhubCompanyNews(
                ticker=ticker,
                articles=[_article(f"news {start}", day)],
            )

        monkeypatch.setattr(cb, "fetch_company_news_range", fake_fetch)
        total = cb.backfill_news_range(
            "AAPL", date(2026, 1, 1), date(2026, 2, 15),
            chunk_days=30, db_path=news_db,
        )
        assert len(calls) == 2
        assert calls[0] == ("2026-01-01", "2026-01-30")
        assert calls[1] == ("2026-01-31", "2026-02-15")
        assert total == 2

    def test_start_after_end_raises(self, news_db):
        import src.finnhub_news.cli_backfill as cb

        with pytest.raises(ValueError):
            cb.backfill_news_range("AAPL", date(2026, 2, 1), date(2026, 1, 1),
                                   db_path=news_db)