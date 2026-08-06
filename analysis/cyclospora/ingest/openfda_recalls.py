"""openFDA food enforcement (recall) reports.

A JSON API with a documented, stable response shape, so unlike the HTML sources
this parser is written for real and fully tested. Recalls give Study 4 dated,
firm-and-commodity-tagged distribution footprints, and the ``distribution_pattern``
free text is the only public per-recall statement of which states were reached.

API docs: https://open.fda.gov/apis/food/enforcement/
No API key needed; unauthenticated use is rate-limited to 240 requests/min and
1,000/day, which is far more than this project needs.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from .base import Source
from .snapshot import Snapshot

__all__ = ["STATE_CODES", "OpenFdaRecalls", "parse_distribution_states"]

_ENDPOINT = "https://api.fda.gov/food/enforcement.json"
_PAGE_SIZE = 100
# openFDA answers 'no documents matched' with 404 rather than an empty result set.
_NO_MATCHES = 404

STATE_CODES = frozenset(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY "
    "DC PR".split()
)

_STATE_NAMES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX",
    "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
    "district of columbia": "DC", "puerto rico": "PR",
}

# Longest names first so "west virginia" is matched before "virginia".
_NAME_PATTERN = re.compile(
    r"\b(" + "|".join(sorted((re.escape(n) for n in _STATE_NAMES), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_CODE_PATTERN = re.compile(r"\b([A-Z]{2})\b")

_NATIONWIDE = re.compile(r"\bnation[- ]?wide\b|\ball 50 states\b|\bthroughout the (?:us|u\.s\.)",
                         re.IGNORECASE)


def parse_distribution_states(pattern: str | None) -> tuple[str, ...]:
    """Extract state codes from openFDA's free-text ``distribution_pattern``.

    The field is unstructured prose written by the recalling firm -- anything from
    "Nationwide" to "CA, OR and WA" to a paragraph naming forty states. Returns
    every state mentioned, or all states for an explicit nationwide statement.

    This is deliberately recall-oriented and imprecise; treat the output as an
    upper bound on reach, not a shipment record.
    """
    if not pattern:
        return ()
    if _NATIONWIDE.search(pattern):
        return tuple(sorted(STATE_CODES))

    found: set[str] = set()
    for match in _NAME_PATTERN.finditer(pattern):
        found.add(_STATE_NAMES[match.group(1).lower()])
    # Only trust bare two-letter codes that are real states; prose is full of
    # capitalised two-letter fragments that are not.
    for match in _CODE_PATTERN.finditer(pattern):
        code = match.group(1)
        if code in STATE_CODES:
            found.add(code)
    return tuple(sorted(found))


def _parse_fda_date(value: str | None) -> dt.date | None:
    if not value:
        return None
    try:
        return dt.datetime.strptime(value.strip(), "%Y%m%d").date()
    except ValueError:
        return None


class OpenFdaRecalls(Source):
    """Cyclospora-relevant food recalls from the FDA Recall Enterprise System."""

    name = "openfda_recalls"
    url = _ENDPOINT
    hypotheses = ("H1", "H2", "H3", "H4", "H5", "H8")

    #: Recalls mentioning the parasite, plus the produce categories under
    #: investigation this season, since many produce recalls cite a different
    #: hazard while sharing a supply chain with an implicated lot.
    search = 'reason_for_recall:"cyclospora"'

    @property
    def default_artifact(self) -> str:
        return "enforcement.json"

    def fetch(self, *, fetch_date: dt.date | None = None) -> list[Snapshot]:
        """Page through the API and store the concatenated results."""
        import httpx

        results: list[dict[str, Any]] = []
        with httpx.Client(timeout=30.0) as client:
            skip = 0
            while True:
                response = client.get(
                    _ENDPOINT,
                    params={"search": self.search, "limit": _PAGE_SIZE, "skip": skip},
                )
                if response.status_code == _NO_MATCHES:
                    # openFDA returns 404 for "no matches", which is not an error here.
                    break
                response.raise_for_status()
                page = response.json().get("results", [])
                results.extend(page)
                if len(page) < _PAGE_SIZE:
                    break
                skip += _PAGE_SIZE

        payload = json.dumps({"results": results}, indent=2).encode("utf-8")
        return [
            self.store.save(
                self.name,
                self.default_artifact,
                payload,
                fetch_date=fetch_date,
                url=f"{_ENDPOINT}?search={self.search}",
            )
        ]

    def parse(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        document = json.loads(snapshot.read_text())
        rows: list[dict[str, Any]] = []
        for record in document.get("results", []):
            states = parse_distribution_states(record.get("distribution_pattern"))
            rows.append(
                {
                    "recall_number": record.get("recall_number"),
                    "event_id": record.get("event_id"),
                    "firm": record.get("recalling_firm"),
                    "firm_state": record.get("state"),
                    "firm_country": record.get("country"),
                    "product_description": record.get("product_description"),
                    "reason": record.get("reason_for_recall"),
                    "classification": record.get("classification"),
                    "status": record.get("status"),
                    "voluntary_mandated": record.get("voluntary_mandated"),
                    "recall_initiation_date": _parse_fda_date(
                        record.get("recall_initiation_date")
                    ),
                    "report_date": _parse_fda_date(record.get("report_date")),
                    "distribution_pattern": record.get("distribution_pattern"),
                    "distribution_states": states,
                    "n_distribution_states": len(states),
                    "source_url": snapshot.url or _ENDPOINT,
                    "snapshot_date": snapshot.fetch_date,
                }
            )
        rows.sort(
            key=lambda r: (r["recall_initiation_date"] or dt.date.min, r["recall_number"] or "")
        )
        return rows
