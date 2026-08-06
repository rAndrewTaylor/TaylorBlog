"""Loader for the hand-curated outbreak timeline.

`data/seed/timeline.csv` holds facts transcribed from published reporting during
the research phase. It exists so that Studies 1-6 have a dated, sourced spine to
work against before the automated ingest layer can run.

Every row carries a `verification` status and this is load-bearing, not
decoration. Almost everything currently reads `unverified_secondary`: it was
transcribed from search-result summaries because this environment's egress proxy
blocks cdc.gov and fda.gov directly (see README). Before any figure derived from
these rows is published, the row must be checked against its `source_url` and
promoted to `verified_primary`.
"""

from __future__ import annotations

import csv
import datetime as dt
from typing import Literal

from pydantic import BaseModel, field_validator

from .config import SEED

__all__ = [
    "TimelineEvent",
    "UnverifiedDataError",
    "Verification",
    "load_timeline",
    "require_verified",
    "unverified",
]

Verification = Literal["verified_primary", "verified_secondary", "unverified_secondary"]

EVENT_TYPES = frozenset(
    {
        "policy",
        "surveillance",
        "lab_signal",
        "lab_result",
        "case_count",
        "cluster",
        "advisory",
        "recall",
        "investigation",
        "hypothesis",
        "death",
        "communication",
    }
)

# Postal codes plus the two aggregate pseudo-regions the sources actually use.
_STATES = frozenset(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
    "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY "
    "DC PR US MIDWEST".split()
)


class TimelineEvent(BaseModel, frozen=True):
    date: dt.date
    event_type: str
    description: str
    states: tuple[str, ...] = ()
    commodity: tuple[str, ...] = ()
    origin: str | None = None
    metric: str | None = None
    value: float | None = None
    source_url: str
    verification: Verification
    notes: str | None = None

    @field_validator("event_type")
    @classmethod
    def _known_event_type(cls, v: str) -> str:
        if v not in EVENT_TYPES:
            raise ValueError(f"unknown event_type {v!r}; add it to EVENT_TYPES deliberately")
        return v

    @field_validator("states", mode="before")
    @classmethod
    def _split_states(cls, v: object) -> object:
        return _split(v)

    @field_validator("commodity", mode="before")
    @classmethod
    def _split_commodity(cls, v: object) -> object:
        return _split(v)

    @field_validator("states")
    @classmethod
    def _known_states(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(v) - _STATES)
        if unknown:
            raise ValueError(f"unknown state codes: {unknown}")
        return v

    @field_validator("source_url")
    @classmethod
    def _real_url(cls, v: str) -> str:
        if not v.startswith("https://"):
            raise ValueError("every timeline row needs an https source_url")
        return v


def _split(v: object) -> object:
    if isinstance(v, str):
        return tuple(part.strip() for part in v.split(",") if part.strip())
    return v


def _blank_to_none(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


def load_timeline(path=None) -> list[TimelineEvent]:
    """Parse and validate the seed timeline, sorted by date."""
    path = path or SEED / "timeline.csv"
    events: list[TimelineEvent] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for lineno, row in enumerate(csv.DictReader(fh), start=2):
            raw_value = _blank_to_none(row.get("value", ""))
            try:
                events.append(
                    TimelineEvent(
                        date=dt.date.fromisoformat(row["date"].strip()),
                        event_type=row["event_type"].strip(),
                        description=row["description"].strip(),
                        states=row.get("states", ""),
                        commodity=row.get("commodity", ""),
                        origin=_blank_to_none(row.get("origin", "")),
                        metric=_blank_to_none(row.get("metric", "")),
                        value=float(raw_value) if raw_value else None,
                        source_url=row["source_url"].strip(),
                        verification=row["verification"].strip(),  # type: ignore[arg-type]
                        notes=_blank_to_none(row.get("notes", "")),
                    )
                )
            except Exception as exc:
                # Re-raised with the line number; a bad row should point at itself.
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return sorted(events, key=lambda e: (e.date, e.event_type))


def unverified(events: list[TimelineEvent] | None = None) -> list[TimelineEvent]:
    """Rows that must be checked against their source before publication."""
    return [e for e in (events or load_timeline()) if e.verification == "unverified_secondary"]


class UnverifiedDataError(RuntimeError):
    """Raised when unverified rows would reach a published figure."""


def require_verified(events: list[TimelineEvent]) -> list[TimelineEvent]:
    """Gate for the writeup pipeline: refuse to publish unverified transcriptions."""
    pending = unverified(events)
    if pending:
        raise UnverifiedDataError(
            f"{len(pending)} timeline rows are still unverified_secondary; "
            "check each against its source_url before publishing figures"
        )
    return events
