"""Constants for the 2026 Cyclospora analysis.

Two pathogen facts drive most of the design and are encoded here:

1. Oocysts are shed unsporulated and need 7-15 days at 22-32C to become infectious,
   so there is no person-to-person transmission. Every case is an independent
   exposure, which is what makes deconvolving the epi curve to contamination timing
   legitimate (see cyclospora.stats.deconvolution).
2. Humans are the only host. Contamination requires human faecal material reaching
   the production environment, which is why the origin/water hypotheses (H7-H10)
   get equal billing with the commodity hypotheses (H1-H5).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SEED = DATA / "seed"
WAREHOUSE = DATA / "warehouse.duckdb"

# The season under study. CDC counts "domestically acquired" cases from May 1.
SEASON_START = "2026-05-01"

# The day before the Taylor Farms recall. Study 6 freezes every input here and asks
# whether the method independently surfaces the answer we already know.
BACKTEST_FREEZE_DATE = "2026-07-16"


# --- Delay distributions -------------------------------------------------------
# Incubation: commonly cited as ~1 week (range 2-14 days) from ingestion to onset.
# Represented as a discrete pmf over days since exposure, index 0 = same day.
# Source: CDC clinical overview; treated as a prior, with sensitivity analysis.
INCUBATION_PMF_DAYS: dict[int, float] = {
    2: 0.02, 3: 0.04, 4: 0.07, 5: 0.11, 6: 0.15, 7: 0.17,
    8: 0.14, 9: 0.10, 10: 0.07, 11: 0.05, 12: 0.04, 13: 0.02, 14: 0.02,
}

# Onset -> report. This is a PLACEHOLDER prior only. Study 5 estimates it empirically
# from the gap between state announcements and CDC count updates; nothing downstream
# should ship using these numbers unexamined.
REPORTING_DELAY_PMF_DAYS_PRIOR: dict[int, float] = {
    3: 0.05, 5: 0.10, 7: 0.15, 10: 0.20, 14: 0.20, 18: 0.15, 21: 0.10, 28: 0.05,
}

# Sporulation window: contamination event -> infectious oocysts on produce.
SPORULATION_DAYS_RANGE = (7, 15)
SPORULATION_TEMP_C_RANGE = (22.0, 32.0)


# --- Pre-registered hypothesis lists -------------------------------------------
# Study 4 fits every commodity and every origin region below. These lists are FIXED
# BEFORE looking at model fit; adding a candidate after seeing results invalidates
# the FDR correction. Historical Cyclospora vehicles + the 2026 CORE-table subjects.
COMMODITIES: tuple[str, ...] = (
    "iceberg_lettuce",
    "leafy_greens_other",
    "spring_mix",
    "cilantro",
    "parsley",
    "basil",
    "scallions",
    "cucumbers",
    "raspberries",
    "blackberries",
    "snow_peas",
)

ORIGIN_REGIONS: tuple[str, ...] = (
    "mexico_central",
    "mexico_baja",
    "mexico_bajio",
    "guatemala",
    "peru",
    "honduras",
    "us_salinas",
    "us_yuma",
    "us_domestic_other",
)

# The 9 states in the iceberg-lettuce outbreak as of 2026-08-03. Study 2 subtracts
# this cluster; the remainder is the "residual" that Tier 1/Tier 2 must explain.
OUTBREAK_LINKED_STATES: tuple[str, ...] = (
    "IN", "KY", "MI", "OH", "WV", "IL", "KS", "OK", "PA",
)

# States publishing their own dashboards, needed because CDC lagged on tracking.
STATE_DASHBOARDS: tuple[str, ...] = ("MI", "OH", "KY", "WV", "IN", "NC", "WA", "VA")


# --- Vocabularies --------------------------------------------------------------
# case_counts.scope: what population a row counts. Mixing these silently is the
# single easiest way to produce a wrong headline number, hence the explicit tag.
SCOPES = ("national_surveillance", "outbreak_linked", "state_reported")
CASE_STATUSES = ("confirmed", "probable", "confirmed_and_probable", "under_investigation")
