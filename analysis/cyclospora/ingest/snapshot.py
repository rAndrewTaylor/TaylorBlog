"""Immutable raw-snapshot store.

CDC and state case counts are revised retroactively. If ingest overwrites a
single "current" file, the time series silently rewrites its own history and any
trend estimated from it is fiction. So every fetch lands under

    data/raw/<source>/<fetch_date>/<name>

and is never modified afterwards. Diffing two fetch_dates is how Study 1 measures
revision behaviour, which is itself evidence for H0b (reporting artifact).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from ..config import RAW

__all__ = ["Snapshot", "SnapshotStore"]


@dataclass(frozen=True)
class Snapshot:
    source: str
    name: str
    fetch_date: dt.date
    path: Path
    sha256: str
    url: str | None = None

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()

    def read_text(self, encoding: str = "utf-8") -> str:
        return self.path.read_text(encoding=encoding, errors="replace")


class SnapshotStore:
    """Content-addressed-ish raw store, one directory per source per fetch date."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else RAW

    def _dir(self, source: str, fetch_date: dt.date) -> Path:
        return self.root / source / fetch_date.isoformat()

    def save(
        self,
        source: str,
        name: str,
        payload: bytes,
        *,
        fetch_date: dt.date | None = None,
        url: str | None = None,
        overwrite: bool = False,
    ) -> Snapshot:
        """Write a payload into the store and record its provenance sidecar."""
        if not source or "/" in source:
            raise ValueError("source must be a simple identifier")
        fetch_date = fetch_date or dt.date.today()
        target_dir = self._dir(source, fetch_date)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name

        digest = hashlib.sha256(payload).hexdigest()
        if target.exists() and not overwrite:
            existing = hashlib.sha256(target.read_bytes()).hexdigest()
            if existing != digest:
                raise FileExistsError(
                    f"{target} already exists with different content. Snapshots are "
                    "immutable; fetch under a new fetch_date rather than overwriting."
                )
        else:
            target.write_bytes(payload)

        sidecar = target.with_suffix(target.suffix + ".meta.json")
        sidecar.write_text(
            json.dumps(
                {
                    "source": source,
                    "name": name,
                    "fetch_date": fetch_date.isoformat(),
                    "url": url,
                    "sha256": digest,
                    "bytes": len(payload),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return Snapshot(source, name, fetch_date, target, digest, url)

    def fetch_dates(self, source: str) -> list[dt.date]:
        base = self.root / source
        if not base.is_dir():
            return []
        out = []
        for child in base.iterdir():
            if child.is_dir():
                try:
                    out.append(dt.date.fromisoformat(child.name))
                except ValueError:
                    continue
        return sorted(out)

    def latest(self, source: str, name: str) -> Snapshot | None:
        for fetch_date in reversed(self.fetch_dates(source)):
            candidate = self._dir(source, fetch_date) / name
            if candidate.exists():
                payload = candidate.read_bytes()
                return Snapshot(
                    source,
                    name,
                    fetch_date,
                    candidate,
                    hashlib.sha256(payload).hexdigest(),
                )
        return None

    def history(self, source: str, name: str) -> list[Snapshot]:
        """Every retained version of one artefact, oldest first."""
        out: list[Snapshot] = []
        for fetch_date in self.fetch_dates(source):
            candidate = self._dir(source, fetch_date) / name
            if candidate.exists():
                payload = candidate.read_bytes()
                out.append(
                    Snapshot(
                        source,
                        name,
                        fetch_date,
                        candidate,
                        hashlib.sha256(payload).hexdigest(),
                    )
                )
        return out

    def changed_between(self, source: str, name: str) -> list[tuple[dt.date, dt.date]]:
        """Consecutive fetch-date pairs where the artefact's content changed."""
        versions = self.history(source, name)
        return [
            (a.fetch_date, b.fetch_date)
            for a, b in itertools.pairwise(versions)
            if a.sha256 != b.sha256
        ]
