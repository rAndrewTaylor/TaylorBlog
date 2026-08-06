"""CLI for the ingest layer.

Run from a machine with network egress; this container's proxy blocks the
upstream hosts (see README).

    python -m cyclospora.ingest.run --list
    python -m cyclospora.ingest.run --source openfda_recalls
    python -m cyclospora.ingest.run --all
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

from .base import Source
from .html_sources import HTML_SOURCES, StateDashboard
from .openfda_recalls import OpenFdaRecalls
from .snapshot import SnapshotStore


def all_sources(store: SnapshotStore | None = None) -> dict[str, Source]:
    store = store or SnapshotStore()
    sources: list[Source] = [OpenFdaRecalls(store)]
    sources.extend(cls(store) for cls in HTML_SOURCES)
    sources.extend(StateDashboard(state, store) for state in StateDashboard.URLS)
    return {source.name: source for source in sources}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cyclospora.ingest.run", description=__doc__)
    parser.add_argument("--source", action="append", default=[], help="source name (repeatable)")
    parser.add_argument("--all", action="store_true", help="fetch every registered source")
    parser.add_argument("--list", action="store_true", help="list sources and exit")
    parser.add_argument("--fetch-date", help="override the snapshot date (YYYY-MM-DD)")
    args = parser.parse_args(argv)

    registry = all_sources()

    if args.list:
        for name, source in sorted(registry.items()):
            hypotheses = ", ".join(source.hypotheses) or "-"
            print(f"{name:22s} {hypotheses:24s} {source.url}")
        return 0

    if not args.all and not args.source:
        parser.error("pass --all, --source NAME, or --list")

    selected = sorted(registry) if args.all else args.source
    unknown = [name for name in selected if name not in registry]
    if unknown:
        parser.error(f"unknown source(s): {', '.join(unknown)}")

    fetch_date = dt.date.fromisoformat(args.fetch_date) if args.fetch_date else None

    failures = 0
    for name in selected:
        try:
            snapshots = registry[name].fetch(fetch_date=fetch_date)
        except Exception as exc:  # network, HTTP, parse-free failures
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for snap in snapshots:
            print(f"ok    {name}: {snap.path} ({snap.sha256[:12]})")

    if failures:
        print(f"\n{failures} source(s) failed.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
