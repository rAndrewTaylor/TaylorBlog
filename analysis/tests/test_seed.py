"""Validate the curated timeline and the guard that stops it reaching publication."""

from __future__ import annotations

import datetime as dt

import pytest

from cyclospora.config import BACKTEST_FREEZE_DATE
from cyclospora.seed import (
    UnverifiedDataError,
    load_timeline,
    require_verified,
    unverified,
)


def test_timeline_parses_and_is_sorted():
    events = load_timeline()
    assert len(events) > 15
    assert events == sorted(events, key=lambda e: (e.date, e.event_type))


def test_every_row_has_a_source():
    for event in load_timeline():
        assert event.source_url.startswith("https://"), event.description


def test_key_outbreak_facts_are_present():
    events = load_timeline()
    by_metric = {(e.date.isoformat(), e.metric): e.value for e in events}

    # The recall, the retraction of the only positive sample, and the deaths.
    assert by_metric[("2026-07-17", "states_distributed")] == 27
    assert by_metric[("2026-07-19", "positive_samples")] == 0
    assert by_metric[("2026-08-03", "deaths")] == 2
    assert by_metric[("2026-08-03", "outbreak_cases")] == 1947


def test_the_unexplained_fraction_is_large():
    """The premise of the whole project: outbreak-linked cases are a small slice
    of the season. If this ever stops being true, the analysis needs rethinking."""
    events = load_timeline()
    national = next(
        e.value for e in events if e.date == dt.date(2026, 8, 3) and e.metric == "confirmed_cases"
    )
    outbreak = next(
        e.value for e in events if e.date == dt.date(2026, 8, 3) and e.metric == "outbreak_cases"
    )
    assert national is not None and outbreak is not None
    assert outbreak / national < 0.25


def test_backtest_freeze_date_has_prior_evidence_but_not_the_answer():
    """Study 6 is only a fair test if the freeze date precedes the recall."""
    freeze = dt.date.fromisoformat(BACKTEST_FREEZE_DATE)
    events = load_timeline()

    recalls = [e for e in events if e.event_type == "recall"]
    assert recalls and all(e.date > freeze for e in recalls), "recall must postdate the freeze"

    before = [e for e in events if e.date <= freeze]
    assert len(before) >= 5, "need real pre-freeze signal for the backtest to mean anything"


def test_unverified_rows_are_blocked_from_publication():
    events = load_timeline()
    pending = unverified(events)
    # Everything is currently transcribed from secondary sources; the gate must fire.
    assert pending, "expected unverified rows while egress is blocked"
    with pytest.raises(UnverifiedDataError, match="unverified_secondary"):
        require_verified(events)


def test_bad_row_is_rejected_with_a_line_number(tmp_path):
    bad = tmp_path / "timeline.csv"
    bad.write_text(
        "date,event_type,description,states,commodity,origin,metric,value,"
        "source_url,verification,notes\n"
        "2026-07-17,recall,x,ZZ,,,,,https://example.com/a,unverified_secondary,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"timeline\.csv:2"):
        load_timeline(bad)
