"""Source protocol: a strict fetch/parse split.

Every source is two independent halves:

* ``fetch()`` touches the network and writes an immutable snapshot. It cannot run
  in this container -- the egress proxy 403s cdc.gov, fda.gov and most news
  domains (see README).
* ``parse()`` takes bytes and returns rows. It is pure, offline and unit-testable
  against committed fixtures.

Keeping them apart is what lets the statistical work proceed while the network
question is unresolved, and it means a parser breaking on an upstream redesign
fails loudly in tests instead of quietly returning nothing.
"""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from typing import Any

from .snapshot import Snapshot, SnapshotStore

__all__ = ["FixtureNeeded", "Source"]


class FixtureNeeded(NotImplementedError):
    """Raised by parsers whose selectors have not been written against real HTML.

    Writing a parser against imagined markup produces code that looks finished and
    silently yields nothing. These raise instead, and each message says exactly
    which snapshot needs to be captured first.
    """


class Source(ABC):
    """One upstream data source."""

    #: Short identifier, used as the snapshot directory name.
    name: str
    #: Canonical URL for provenance.
    url: str
    #: Which hypotheses this source bears on, for the writeup's data-provenance table.
    hypotheses: tuple[str, ...] = ()

    def __init__(self, store: SnapshotStore | None = None) -> None:
        self.store = store or SnapshotStore()

    @abstractmethod
    def fetch(self, *, fetch_date: dt.date | None = None) -> list[Snapshot]:
        """Retrieve raw bytes from upstream and persist them. Requires network."""

    @abstractmethod
    def parse(self, snapshot: Snapshot) -> list[dict[str, Any]]:
        """Turn one raw snapshot into canonical rows. Pure and offline."""

    def latest_rows(self) -> list[dict[str, Any]]:
        snapshot = self.store.latest(self.name, self.default_artifact)
        return self.parse(snapshot) if snapshot else []

    @property
    def default_artifact(self) -> str:
        return "index.html"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}>"
