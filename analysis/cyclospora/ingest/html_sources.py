"""HTML sources: CDC, FDA, BioFire and the state dashboards.

These all need a real captured page before their parsers can be written. The
fetch half is implemented and correct; the parse half raises ``FixtureNeeded``
with the exact command to capture the fixture.

That is deliberate. Writing selectors against imagined markup yields code that
looks complete, passes no meaningful test, and returns an empty table in
production -- which in this project would read as "no cases" rather than "parser
broken". Refusing is the safer default.

To bring one online (from a machine with egress):

    make ingest      # or: python -m cyclospora.ingest.run --source cdc_surveillance
    cp data/raw/cdc_surveillance/<date>/index.html tests/fixtures/
    # then write parse() against the fixture and add a test asserting real counts
"""

from __future__ import annotations

import datetime as dt
from typing import Any, ClassVar

from .base import FixtureNeeded, Source
from .snapshot import Snapshot

__all__ = [
    "HTML_SOURCES",
    "BioFireTrends",
    "CdcOutbreak",
    "CdcSurveillance",
    "FdaCoreTable",
    "StateDashboard",
]


class _HtmlSource(Source):
    """Fetch-and-store for a single page; parsing left to subclasses."""

    def fetch(self, *, fetch_date: dt.date | None = None) -> list[Snapshot]:
        import httpx

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            response = client.get(
                self.url,
                headers={"User-Agent": "cyclospora-2026-analysis (research; contact via repo)"},
            )
            response.raise_for_status()
            payload = response.content

        return [
            self.store.save(
                self.name,
                self.default_artifact,
                payload,
                fetch_date=fetch_date,
                url=self.url,
            )
        ]

    def parse(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        raise FixtureNeeded(
            f"{type(self).__name__}.parse is not written yet. Capture a fixture first:\n"
            f"  python -m cyclospora.ingest.run --source {self.name}\n"
            f"  cp data/raw/{self.name}/<date>/{self.default_artifact} tests/fixtures/\n"
            f"then write the selectors against it and add a test with real expected values."
        )


class BioFireTrends(_HtmlSource):
    """Percent positivity for C. cayetanensis on the FilmArray GI panel.

    The single most important source in the project: it is the denominator that
    separates a real incidence rise (H0c) from wider panel adoption (H0a). The
    published +10.8% national / +27.5% Midwest year-on-year figures for
    2026-06-26..07-05 came from here.

    The dashboard is JavaScript-driven, so the useful target is very likely its
    backing JSON endpoint rather than the rendered HTML -- find it in the browser
    network tab and point ``url`` at that instead of parsing the page.
    """

    name = "biofire_trends"
    url = "https://syndromictrends.com/"
    hypotheses = ("H0a", "H0b", "H0c")


class CdcSurveillance(_HtmlSource):
    """National lab-confirmed domestically acquired counts, by state."""

    name = "cdc_surveillance"
    url = "https://www.cdc.gov/cyclosporiasis/php/surveillance/index.html"
    hypotheses = ("H0b", "H0c", "H1")


class CdcOutbreak(_HtmlSource):
    """The July 2026 outbreak pages: case counts, locations, investigation status."""

    name = "cdc_outbreak"
    url = "https://www.cdc.gov/cyclosporiasis/outbreaks/07-26/investigation.html"
    hypotheses = ("H1",)

    #: The outbreak microsite spans several pages; all are captured per fetch.
    pages: ClassVar[dict[str, str]] = {
        "investigation.html": "https://www.cdc.gov/cyclosporiasis/outbreaks/07-26/investigation.html",
        "locations.html": "https://www.cdc.gov/cyclosporiasis/outbreaks/07-26/locations.html",
        "index.html": "https://www.cdc.gov/cyclosporiasis/outbreaks/07-26/index.html",
    }

    @property
    def default_artifact(self) -> str:
        return "investigation.html"

    def fetch(self, *, fetch_date: dt.date | None = None) -> list[Snapshot]:
        import httpx

        snapshots: list[Snapshot] = []
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for artifact, page_url in self.pages.items():
                response = client.get(
                    page_url,
                    headers={"User-Agent": "cyclospora-2026-analysis (research; contact via repo)"},
                )
                response.raise_for_status()
                snapshots.append(
                    self.store.save(
                        self.name,
                        artifact,
                        response.content,
                        fetch_date=fetch_date,
                        url=page_url,
                    )
                )
        return snapshots


class FdaCoreTable(_HtmlSource):
    """FDA CORE outbreak investigation table -- all open Cyclospora references.

    Six were open simultaneously as of 2026-07-30. Whether they stay separable is
    the practical test of H6 against H7.
    """

    name = "fda_core"
    url = "https://www.fda.gov/food/outbreaks-foodborne-illness/investigations-foodborne-illness-outbreaks"
    hypotheses = ("H3", "H6", "H8")


class StateDashboard(_HtmlSource):
    """A single state health department dashboard.

    State counts matter because CDC lagged on tracking and because states differ
    on whether probable cases are included -- the exact heterogeneity H0b predicts.
    """

    hypotheses = ("H0b", "H2", "H6")

    URLS: ClassVar[dict[str, str]] = {
        "MI": "https://www.michigan.gov/mdhhs/keep-mi-healthy/infectious-diseases/infectious-disease-outbreaks",
        "WA": "https://doh.wa.gov/you-and-your-family/illness-and-disease-z/foodborne-illness/outbreaks/2026-cyclosporiasis-outbreak",
    }

    def __init__(self, state: str, store=None) -> None:
        if state not in self.URLS:
            raise ValueError(
                f"no dashboard URL recorded for {state!r}; add it to StateDashboard.URLS "
                "after confirming the state publishes one"
            )
        super().__init__(store)
        self.state = state
        self.name = f"state_{state.lower()}"
        self.url = self.URLS[state]


HTML_SOURCES: tuple[type[_HtmlSource], ...] = (
    BioFireTrends,
    CdcSurveillance,
    CdcOutbreak,
    FdaCoreTable,
)
