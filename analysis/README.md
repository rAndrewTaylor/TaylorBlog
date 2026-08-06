# What is actually causing the 2026 Cyclospora outbreak?

A hypothesis-discriminating analysis of the largest recorded U.S. cyclosporiasis season.

## The question

One outbreak has a named vehicle: FDA traceback converged on Taylor Farms de Mexico shredded
iceberg lettuce from central Mexico, served at Taco Bell locations. As of 2026-08-03 that outbreak
stood at 1,947 cases across 9 states with 2 deaths — and **no product sample ever tested positive**;
the single border-collected positive was retracted as a false amplification on 2026-07-19.

Meanwhile CDC surveillance reported ~10,468 lab-confirmed domestically acquired cases since May 1,
and FDA's CORE table carried **six concurrent Cyclospora investigations**, several with no
identified product. So roughly 80–90% of the season is unexplained. That gap is what this project
is about.

Full hypothesis set, study design, and guardrails: `../` plan document. Short version below.

## What makes this tractable

Two pathogen facts do a lot of work, and they are encoded in `cyclospora/config.py`:

1. **No person-to-person transmission.** Oocysts are shed unsporulated and need 7–15 days at
   22–32 °C to become infectious. The epi curve is therefore a *pure exposure curve* — a plain
   convolution of independent exposures with a delay kernel, with no feedback term. That makes
   back-projection to contamination timing legitimate here in a way it is not for a communicable
   disease. See `cyclospora/stats/deconvolution.py`.
2. **Humans are the only host.** Contamination requires human faecal material reaching the
   production environment. The causal chain is necessarily human waste → water or soil → produce,
   which is why the water/origin hypotheses get equal billing with the commodity hypotheses.

## Hypotheses

| Tier | | |
|---|---|---|
| **0** | H0a detection artifact (GI-panel adoption) / H0b reporting artifact / H0c real increase | Nothing downstream means anything until this is settled |
| **1** | H1 iceberg lettuce · H2 cilantro/parsley/basil · H3 scallions/cucumbers · H4 berries · H5 spring mix · H6 several coinciding outbreaks | Which vehicle(s) |
| **2** | H7 shared contaminated water in a growing region · H8 shared packing node · H9 farmworker sanitation · H10 weather-driven contamination | Shared upstream cause — explains why *multiple* commodities lit up at once |

The Tier 2 hypotheses are the ones the official investigation has least addressed, and H7 matches
the actual pattern of this season: traceback converging on a region but never on a product.

## Status

| Component | State |
|---|---|
| `cyclospora/stats/deconvolution.py` | Implemented, tested against synthetic ground truth |
| `cyclospora/stats/scan.py` | Implemented (Kulldorff Poisson scan), tested |
| `cyclospora/stats/horserace.py` | Implemented (origin-vs-commodity), tested |
| `cyclospora/stats/fdr.py` | Implemented, tested against the published BH worked example |
| `cyclospora/ingest/snapshot.py` | Implemented, tested — immutable snapshot store |
| `cyclospora/ingest/openfda_recalls.py` | Implemented, tested (JSON API, known shape) |
| `cyclospora/ingest/html_sources.py` | **Fetch only.** Parsers raise `FixtureNeeded` — see below |
| `data/seed/timeline.csv` | 24 curated events, all `unverified_secondary` — see below |
| Studies 1–6 | Not started — blocked on ingest |
| `writeup/` | Not started |

`make test` → 44 passing. `make lint` → clean.

## Two blockers, both deliberate and both visible in code

### 1. Network egress

This container's proxy 403s `CONNECT` to cdc.gov, fda.gov, syndromictrends.com and most news
domains — including the `api.fda.gov` JSON endpoint, confirmed by running
`python -m cyclospora.ingest.run --source openfda_recalls` here (`ProxyError: 403 Forbidden`).
Only the hosted search tool reaches the open web. So:

- Every source's `fetch()` is written but **cannot run here**.
- HTML parsers are **not** written. They raise `FixtureNeeded` with the exact capture command
  rather than guessing at markup. A parser written against imagined HTML looks finished, passes no
  real test, and returns an empty table — which in this project would read as *"no cases"* rather
  than *"parser broken"*.

To unblock, either widen the environment's network policy
(https://code.claude.com/docs/en/claude-code-on-the-web) or run ingest locally and commit the
snapshots:

```bash
python -m cyclospora.ingest.run --list
python -m cyclospora.ingest.run --all
cp data/raw/cdc_surveillance/<date>/index.html tests/fixtures/
# then write parse() against the fixture, with a test asserting real counts
```

### 2. Unverified seed data

`data/seed/timeline.csv` was transcribed from search-result summaries, not from reading the primary
pages — because of blocker 1. Every row is tagged `unverified_secondary` and carries its
`source_url`. `cyclospora.seed.require_verified()` **raises** if any unverified row would reach a
published figure. Check each row against its source and promote it to `verified_primary` before
publishing anything.

The rows also preserve the contradictions rather than smoothing them — 1,645 vs 10,468 vs 18,000
depending on source, date, and whether probable cases are counted. Reconciling those is Study 1,
not a preprocessing step.

## The one experiment that matters

**Study 6.** Freeze every input at 2026-07-16, the day before the Taylor Farms recall, and re-run
the clustering and horse race. Does central-Mexico iceberg lettuce surface for the MI/OH/KY/WV
cluster? Report the rank honestly whatever it is. A method that only works when you already know the
answer is a negative result to publish, not a model to retune until it passes.
`BACKTEST_FREEZE_DATE` is in `config.py` and `tests/test_seed.py` asserts the recall postdates it.

## Known limits

- Public aggregate data only: state × week counts, no line lists, no interview data, no purchase
  records. Every association here is **ecological**. A high-ranked candidate is a lead for
  investigators, not a finding of cause.
- Cilantro, parsley and scallions largely move together from the same regions in the same season.
  If they turn out to be mutually collinear, "these cannot be separated with public data" is the
  result — `HorseRaceResult.collinear_pairs()` exists to force that admission rather than let a
  ranking imply confidence it hasn't earned.
- **The decisive missing dataset** is CDC's 8-marker targeted-amplicon genotyping with ensemble
  clustering, which is what actually separates "one vehicle" from "six". It is not public. Request
  it / file a FOIA early; turnaround is long.
- Conclusions name commodities, growing regions and mechanisms. Not companies.

## Layout

```
cyclospora/
  config.py        pathogen constants, pre-registered candidate lists, freeze date
  seed.py          curated timeline loader + the publication gate
  stats/           deconvolution, scan statistic, horse race, FDR
  ingest/          all network I/O; strict fetch/parse split
  transform/       raw snapshots -> canonical tables (not started)
  studies/         studies 1-6 (not started)
data/
  raw/             immutable snapshots, data/raw/<source>/<fetch_date>/
  seed/timeline.csv
tests/
```

Note the sibling `TaylorBlog/` Django project is a 2016-era Python 2.7 / Mezzanine skeleton. It is
unrelated to this analysis and is not a publishing target in its current state.

## Setup

```bash
make install   # uv sync
make test
make lint
```
