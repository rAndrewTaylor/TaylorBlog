"""Ingest tests: the snapshot store's immutability guarantee and the openFDA parser."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from cyclospora.ingest.base import FixtureNeeded
from cyclospora.ingest.html_sources import HTML_SOURCES, BioFireTrends, StateDashboard
from cyclospora.ingest.openfda_recalls import OpenFdaRecalls, parse_distribution_states
from cyclospora.ingest.snapshot import SnapshotStore


@pytest.fixture()
def store(tmp_path) -> SnapshotStore:
    return SnapshotStore(tmp_path)


def test_snapshot_roundtrip(store):
    snap = store.save("cdc", "index.html", b"<html>hi</html>", fetch_date=dt.date(2026, 8, 1))
    assert snap.read_bytes() == b"<html>hi</html>"
    assert store.latest("cdc", "index.html").fetch_date == dt.date(2026, 8, 1)

    sidecar = snap.path.with_suffix(snap.path.suffix + ".meta.json")
    meta = json.loads(sidecar.read_text())
    assert meta["sha256"] == snap.sha256
    assert meta["bytes"] == len(b"<html>hi</html>")


def test_snapshots_are_immutable(store):
    """Overwriting a snapshot with different content would silently rewrite history."""
    store.save("cdc", "index.html", b"v1", fetch_date=dt.date(2026, 8, 1))
    with pytest.raises(FileExistsError, match="immutable"):
        store.save("cdc", "index.html", b"v2", fetch_date=dt.date(2026, 8, 1))

    # Re-saving identical bytes is fine -- ingest reruns should be idempotent.
    store.save("cdc", "index.html", b"v1", fetch_date=dt.date(2026, 8, 1))


def test_revision_history_is_visible(store):
    """Study 1 measures CDC's retroactive revisions by diffing fetch dates."""
    store.save("cdc", "index.html", b"1645 cases", fetch_date=dt.date(2026, 7, 13))
    store.save("cdc", "index.html", b"1645 cases", fetch_date=dt.date(2026, 7, 20))
    store.save("cdc", "index.html", b"10468 cases", fetch_date=dt.date(2026, 8, 3))

    assert len(store.history("cdc", "index.html")) == 3
    changes = store.changed_between("cdc", "index.html")
    assert changes == [(dt.date(2026, 7, 20), dt.date(2026, 8, 3))]
    assert store.latest("cdc", "index.html").read_bytes() == b"10468 cases"


def test_missing_source_is_empty_not_an_error(store):
    assert store.fetch_dates("nope") == []
    assert store.latest("nope", "index.html") is None


# --- openFDA -------------------------------------------------------------------


def test_parses_openfda_recall_records(store, tmp_path):
    payload = {
        "results": [
            {
                "recall_number": "F-0001-2026",
                "event_id": "90001",
                "recalling_firm": "Example Produce Co",
                "state": "CA",
                "country": "United States",
                "product_description": "Shredded iceberg lettuce, 5 lb bag",
                "reason_for_recall": "Potential Cyclospora contamination",
                "classification": "Class I",
                "status": "Ongoing",
                "voluntary_mandated": "Voluntary: Firm initiated",
                "recall_initiation_date": "20260717",
                "report_date": "20260723",
                "distribution_pattern": "Distributed in Michigan, Ohio, Kentucky and WV.",
            }
        ]
    }
    snap = store.save(
        "openfda_recalls",
        "enforcement.json",
        json.dumps(payload).encode(),
        fetch_date=dt.date(2026, 8, 5),
    )

    rows = OpenFdaRecalls(store).parse(snap)
    assert len(rows) == 1
    row = rows[0]
    assert row["firm"] == "Example Produce Co"
    assert row["recall_initiation_date"] == dt.date(2026, 7, 17)
    assert row["report_date"] == dt.date(2026, 7, 23)
    assert set(row["distribution_states"]) == {"MI", "OH", "KY", "WV"}
    assert row["n_distribution_states"] == 4
    assert row["snapshot_date"] == dt.date(2026, 8, 5)


def test_empty_openfda_response_parses_to_nothing(store):
    snap = store.save(
        "openfda_recalls", "enforcement.json", b'{"results": []}', fetch_date=dt.date(2026, 8, 5)
    )
    assert OpenFdaRecalls(store).parse(snap) == []


def test_malformed_recall_dates_do_not_crash(store):
    payload = {"results": [{"recall_number": "F-2", "recall_initiation_date": "notadate"}]}
    snap = store.save(
        "openfda_recalls",
        "enforcement.json",
        json.dumps(payload).encode(),
        fetch_date=dt.date(2026, 8, 5),
    )
    rows = OpenFdaRecalls(store).parse(snap)
    assert rows[0]["recall_initiation_date"] is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Nationwide", 52),  # 50 states + DC + PR
        ("Distributed in CA, OR and WA", 3),
        ("Shipped to West Virginia and Virginia", 2),
        ("", 0),
        (None, 0),
    ],
)
def test_distribution_pattern_extraction(text, expected):
    assert len(parse_distribution_states(text)) == expected


def test_west_virginia_is_not_read_as_virginia():
    """Longest-match ordering matters: this outbreak involves both states."""
    assert parse_distribution_states("West Virginia only") == ("WV",)
    assert set(parse_distribution_states("Virginia and West Virginia")) == {"VA", "WV"}


def test_random_capitals_are_not_mistaken_for_states():
    assert parse_distribution_states("Sold by ABC Co under the XY brand") == ()


# --- HTML sources --------------------------------------------------------------


def test_html_parsers_refuse_rather_than_return_nothing(store):
    """An unwritten parser must raise, not quietly imply there were no cases."""
    snap = store.save("biofire_trends", "index.html", b"<html></html>")
    with pytest.raises(FixtureNeeded, match="Capture a fixture first"):
        BioFireTrends(store).parse(snap)


def test_every_html_source_declares_url_and_hypotheses():
    for cls in HTML_SOURCES:
        assert cls.url.startswith("https://"), cls
        assert cls.hypotheses, f"{cls.__name__} must say which hypotheses it bears on"
        assert cls.name and "/" not in cls.name


def test_state_dashboard_requires_a_known_url():
    with pytest.raises(ValueError, match="no dashboard URL recorded"):
        StateDashboard("ZZ")
    assert StateDashboard("MI").name == "state_mi"
