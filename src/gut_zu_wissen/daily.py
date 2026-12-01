"""Article of the week and the weekly run (phase 3; design: "Betrieb", "Fehlerbehandlung";
spike S8, docs/spikes/s8-artikel-des-tages.md).

The weekly run chooses among the articles of the day of the last seven full days (the day of the
run excluded): the one with the most page views on its day, after the gates. The others follow
in the same order as substitutes, then the random featured articles.

Source: the German Wikipedia lists every day's featured article ("Artikel des Tages") on
`Wikipedia:Hauptseite/Artikel des Tages/Chronologie <year>`, one line per day,
`* DD.MM.YYYY [[Title]]`, written by a bot at 23:00 UTC for the next day. The weekday pages
(`.../Montag` and so on) carry the same title as `LEMMA` with a `DATUM`; they are the fallback.

Substitutes come from the members of `Kategorie:Wikipedia:Exzellent` and
`Kategorie:Wikipedia:Lesenswert`, in a random order seeded with the date. A candidate is checked
against the living-person gate and the repeat gate (D4) before it is chosen; a rejected candidate
costs nothing and does not count towards the limit. After a gate failure, an exhausted budget or an
unknown article the day moves on to the next substitute, at most `substitute_articles_max` times;
then the episode is dropped. A Jev abort drops the episode at once (no substitute, error table).

The weekly decisions are pure functions or take their collaborators as arguments; tests use fakes.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Protocol
from urllib.parse import quote

import httpx

from gut_zu_wissen.fetch import USER_AGENT, ArticleNotFoundError, WikipediaApi
from gut_zu_wissen.gates import is_living_person, repeat_gate_allows
from gut_zu_wissen.orchestrator import GateFailure, JevAbortFailure

# Explicit name: run as `python -m`, `__name__` is "__main__", outside the package logger.
log = logging.getLogger("gut_zu_wissen.daily")

CHRONOLOGY_PAGE = "Wikipedia:Hauptseite/Artikel des Tages/Chronologie {year}"
WEEKDAY_PAGE = "Wikipedia:Hauptseite/Artikel des Tages/{weekday}"
WEEKDAYS = ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag")
PAGEVIEWS_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "de.wikipedia/all-access/user/{title}/daily/{day}/{day}"
)
FEATURED_CATEGORIES = ("Kategorie:Wikipedia:Exzellent", "Kategorie:Wikipedia:Lesenswert")

_LINK = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")


class ArticleOfTheDayError(Exception):
    """No article of the day could be found for the date."""


class PageviewsApi(Protocol):
    def views(self, title: str, day: date) -> int | None:
        """Page views of the article on `day` (all access, users); None if there is no data."""
        ...


class HttpPageviews:
    """Wikimedia REST pageviews API (descriptive User-Agent, one request at a time)."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30)

    def views(self, title: str, day: date) -> int | None:
        url = PAGEVIEWS_URL.format(
            title=quote(title.replace(" ", "_"), safe=""), day=day.strftime("%Y%m%d")
        )
        response = self._client.get(url)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        items = response.json().get("items", [])
        return int(items[0]["views"]) if items else None


# ---------------------------------------------------------------- pure parsing


def parse_chronology(wikitext: str, day: date) -> str | None:
    """Title of the article of `day` in the chronology page, or None."""
    prefix = f"* {day.day:02d}.{day.month:02d}.{day.year} "
    for line in wikitext.splitlines():
        if line.startswith(prefix):
            match = _LINK.search(line[len(prefix) :])
            if match:
                return match.group(1).strip()
    return None


def parse_weekday_page(wikitext: str, day: date) -> str | None:
    """`LEMMA` of a weekday page whose `DATUM` is `day`, or None."""
    datum = re.search(r"^\|DATUM\s*=\s*(\S+)", wikitext, re.MULTILINE)
    lemma = re.search(r"^\|LEMMA\s*=\s*(.+?)\s*$", wikitext, re.MULTILINE)
    if not datum or not lemma or datum.group(1) != f"{day.day:02d}.{day.month:02d}.{day.year}":
        return None
    return lemma.group(1).strip() or None


def week_days(run_day_: date, length: int) -> list[date]:
    """The `length` full days before `run_day_`, oldest first."""
    return [run_day_ - timedelta(days=n) for n in range(length, 0, -1)]


def rank_by_views(views: Mapping[str, int | None]) -> list[str]:
    """Titles with the most views first; no data counts as 0; ties by title."""
    return sorted(views, key=lambda title: (-(views[title] or 0), title))


def candidate_order(titles: Sequence[str], excluded: set[str], seed: str) -> list[str]:
    """The titles without `excluded`, in a random order that is fixed by `seed`."""
    pool = sorted(set(titles) - excluded)
    random.Random(seed).shuffle(pool)
    return pool


# ---------------------------------------------------------------- Wikipedia access


def _page_text(api: WikipediaApi, title: str) -> str | None:
    data = api.query(
        action="query",
        titles=title,
        prop="revisions",
        rvprop="content",
        rvslots="main",
        formatversion="2",
        format="json",
    )
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    return pages[0]["revisions"][0]["slots"]["main"]["content"]


def article_of_the_day(api: WikipediaApi, day: date) -> str:
    """The article of the day, from the chronology and then from the weekday page."""
    text = _page_text(api, CHRONOLOGY_PAGE.format(year=day.year))
    title = parse_chronology(text, day) if text else None
    if title:
        return title
    text = _page_text(api, WEEKDAY_PAGE.format(weekday=WEEKDAYS[day.weekday()]))
    title = parse_weekday_page(text, day) if text else None
    if title:
        return title
    raise ArticleOfTheDayError(f"No article of the day found for {day.isoformat()}.")


def week_titles(api: WikipediaApi, pageviews: PageviewsApi, days: Sequence[date]) -> list[str]:
    """The articles of the day of `days` (each once), most page views on their day first."""
    views: dict[str, int | None] = {}
    for day in days:
        try:
            title = article_of_the_day(api, day)
        except ArticleOfTheDayError as exc:
            log.warning("%s", exc)
            continue
        if title not in views:
            views[title] = pageviews.views(title, day)
    return rank_by_views(views)


def featured_titles(api: WikipediaApi) -> list[str]:
    """Main-namespace members of the featured-article categories (about 7,500 titles)."""
    titles: list[str] = []
    for category in FEATURED_CATEGORIES:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": "0",
            "cmlimit": "500",
            "format": "json",
        }
        while True:
            data = api.query(**params)
            titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
            more = data.get("continue", {}).get("cmcontinue")
            if not more:
                break
            params["cmcontinue"] = more
    return titles


def categories_of(api: WikipediaApi, title: str) -> list[str] | None:
    """Categories of an article, None if it does not exist."""
    data = api.query(
        action="query",
        titles=title,
        prop="categories",
        cllimit="500",
        redirects="1",
        formatversion="2",
        format="json",
    )
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    return [c["title"] for c in pages[0].get("categories", [])]


# ---------------------------------------------------------------- the day


@dataclass
class DayResult:
    """What the daily run did; `episode_id` is set if an episode was produced."""

    episode_id: str | None = None
    tried: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dropped_reason: str | None = None


def candidate_rejection(
    categories: list[str] | None,
    last_published: datetime | None,
    now: datetime,
    repeat_months: int,
) -> str | None:
    """Why a substitute candidate is not allowed (living person, D4), or None."""
    if categories is None:
        return "does not exist"
    if is_living_person(categories):
        return "living person"
    if not repeat_gate_allows(last_published, now, repeat_months):
        return "episode published less than the repeat period ago"
    return None


def run_day(
    title: str,
    substitutes: Iterator[str],
    max_substitutes: int,
    run_episode: Callable[[str], str],
    check_candidate: Callable[[str], str | None],
) -> DayResult:
    """Run the article of the day; on failure the substitutes in turn.

    `run_episode(title)` returns the episode ID or raises `GateFailure` (or `JevAbortFailure`),
    or `ArticleNotFoundError`. `check_candidate(title)` returns the reason a
    substitute is not allowed, or None.
    """
    result = DayResult()
    current = title
    used = 0
    while True:
        result.tried.append(current)
        try:
            result.episode_id = run_episode(current)
            return result
        except JevAbortFailure as exc:
            result.dropped_reason = f"Jev abort with '{current}', no substitute: {exc}"
            return result
        except (GateFailure, ArticleNotFoundError) as exc:
            result.notes.append(f"'{current}' failed: {exc}")
        if used >= max_substitutes:
            result.dropped_reason = (
                f"'{title}' and {max_substitutes} substitute(s) failed; the episode is dropped."
            )
            return result
        current = _next_allowed(substitutes, check_candidate, result)
        if current is None:
            result.dropped_reason = "No allowed substitute article left; the episode is dropped."
            return result
        used += 1


def _next_allowed(
    substitutes: Iterator[str], check: Callable[[str], str | None], result: DayResult
) -> str | None:
    for candidate in substitutes:
        reason = check(candidate)
        if reason is None:
            return candidate
        result.notes.append(f"Substitute '{candidate}' rejected: {reason}")
    return None


# ---------------------------------------------------------------- entry point


def _substitutes(
    api: WikipediaApi, week: Sequence[str], excluded: set[str], seed: str
) -> Iterator[str]:
    """The substitute candidates: the rest of the week, then the random featured articles.

    The category lists are fetched when the first featured candidate is needed.
    """
    yield from week
    yield from candidate_order(featured_titles(api), excluded | set(week), seed)


def main() -> int:
    """`python -m gut_zu_wissen.daily`: the episode of the week; exit 1 if it is dropped."""
    from datetime import UTC

    from gut_zu_wissen.archive import last_published
    from gut_zu_wissen.fetch import HttpWikipediaApi
    from gut_zu_wissen.intro_outro import FixedAudioError
    from gut_zu_wissen.logs import setup_logging
    from gut_zu_wissen.run import (
        ARCHIVE_ROOT,
        MissingKeyError,
        load_config,
        report_success,
        run_title,
        write_job_summary,
    )

    setup_logging()
    config = load_config()
    now = datetime.now(UTC)
    day = now.date()
    api = HttpWikipediaApi()
    quotas = config["quotas"]
    week = week_titles(api, HttpPageviews(), week_days(day, quotas["week_days"]))
    seed = day.isoformat()

    def check(candidate: str) -> str | None:
        return candidate_rejection(
            categories_of(api, candidate),
            last_published(ARCHIVE_ROOT, candidate),
            now,
            quotas["repeat_gate_months"],
        )

    def run_episode(name: str) -> str:
        log.info("Weekly run: '%s'", name)
        return run_title(config, name)

    notes: list[str] = []
    if not week:
        notes.append(
            f"No article of the day found for the {quotas['week_days']} days before {day}."
        )
    substitutes = _substitutes(api, week, set(), seed)
    # The first allowed candidate takes the place of the article of the week.
    first = next((c for c in substitutes if check(c) is None), "")
    try:
        if not first:
            result = DayResult(dropped_reason="No article of the week and no allowed substitute.")
        else:
            result = run_day(
                first, substitutes, quotas["substitute_articles_max"], run_episode, check
            )
    except (MissingKeyError, FixedAudioError) as exc:
        print(f"::error::Aborted: {exc}")
        write_job_summary(f"## Weekly run aborted\n\n{exc}")
        return 1
    result.notes[:0] = notes
    summary = "\n".join(f"- {n}" for n in result.notes)
    if result.episode_id:
        write_job_summary(
            f"## Weekly run\n\nArticles tried: {', '.join(result.tried)}\n\n{summary}"
        )
        report_success(result.episode_id)
        return 0
    print(f"::error::Episode dropped: {result.dropped_reason}")
    write_job_summary(f"## Episode dropped\n\n{result.dropped_reason}\n\n{summary}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
