"""
Geographic and race/ethnicity harmonization shared by every data source.

Follows design_document.pdf section 9 ("Data Harmonization Strategy"):
  - state FIPS codes are the geographic join key, not state names
  - each source's race/ethnicity labels are mapped to one canonical set
    through an explicit crosswalk, with the source's own definition recorded
  - the source label is kept in `original_category` so it can be recovered
  - CDC "single race" categories are not assumed identical to NCES categories

Why the race categories do not line up exactly (design doc section 19,
decision #3): NCES Table 219.85b excludes Hispanic persons from its race
categories (table footnote: "Race categories exclude persons of Hispanic
ethnicity"). Our CDC WONDER natality query left Hispanic origin at
"All Origins", so each WONDER race category includes both Hispanic and
non-Hispanic mothers. The two sources therefore define "White", "Black",
etc. slightly differently. Rather than hide this, every row carries a
`race_comparable_to_nces` flag saying which definition it uses.
"""

import pandas as pd

# --- Geographic lookups ---------------------------------------------------

# Two-digit Census FIPS code for each of the 50 states plus DC. This is the
# join key used by every merge in data_cleaning.py.
STATE_FIPS = {
    "Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05",
    "California": "06", "Colorado": "08", "Connecticut": "09", "Delaware": "10",
    "District of Columbia": "11", "Florida": "12", "Georgia": "13", "Hawaii": "15",
    "Idaho": "16", "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20",
    "Kentucky": "21", "Louisiana": "22", "Maine": "23", "Maryland": "24",
    "Massachusetts": "25", "Michigan": "26", "Minnesota": "27", "Mississippi": "28",
    "Missouri": "29", "Montana": "30", "Nebraska": "31", "Nevada": "32",
    "New Hampshire": "33", "New Jersey": "34", "New Mexico": "35", "New York": "36",
    "North Carolina": "37", "North Dakota": "38", "Ohio": "39", "Oklahoma": "40",
    "Oregon": "41", "Pennsylvania": "42", "Rhode Island": "44", "South Carolina": "45",
    "South Dakota": "46", "Tennessee": "47", "Texas": "48", "Utah": "49",
    "Vermont": "50", "Virginia": "51", "Washington": "53", "West Virginia": "54",
    "Wisconsin": "55", "Wyoming": "56",
}

# Used to filter raw tables down to the 51 study jurisdictions (drops rows
# such as "United States", Puerto Rico, and footnote text).
US_STATES_PLUS_DC = set(STATE_FIPS.keys())

# USPS postal abbreviations. Plotly's US choropleth maps identify states by
# these codes, so they are needed for the maps only; they are never used
# as a join key.
STATE_ABBREV = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}


def add_state_abbrev(df: pd.DataFrame, state_col: str = "state") -> pd.DataFrame:
    """Return a copy of `df` with a `state_abbrev` column (e.g. "MD")
    looked up from the state-name column."""
    df = df.copy()
    df["state_abbrev"] = df[state_col].map(STATE_ABBREV)
    return df


# Census Bureau 4-region scheme. Region is the geographic variable in the
# main regressions (RQ4): 51 state dummies cannot be combined with the
# state-level poverty and insurance covariates, and would use up most of
# the degrees of freedom. DC is in the South, as in the Census definition.
CENSUS_REGION = {
    "Connecticut": "Northeast", "Maine": "Northeast", "Massachusetts": "Northeast",
    "New Hampshire": "Northeast", "Rhode Island": "Northeast", "Vermont": "Northeast",
    "New Jersey": "Northeast", "New York": "Northeast", "Pennsylvania": "Northeast",

    "Illinois": "Midwest", "Indiana": "Midwest", "Michigan": "Midwest",
    "Ohio": "Midwest", "Wisconsin": "Midwest", "Iowa": "Midwest",
    "Kansas": "Midwest", "Minnesota": "Midwest", "Missouri": "Midwest",
    "Nebraska": "Midwest", "North Dakota": "Midwest", "South Dakota": "Midwest",

    "Delaware": "South", "District of Columbia": "South", "Florida": "South",
    "Georgia": "South", "Maryland": "South", "North Carolina": "South",
    "South Carolina": "South", "Virginia": "South", "West Virginia": "South",
    "Alabama": "South", "Kentucky": "South", "Mississippi": "South",
    "Tennessee": "South", "Arkansas": "South", "Louisiana": "South",
    "Oklahoma": "South", "Texas": "South",

    "Arizona": "West", "Colorado": "West", "Idaho": "West", "Montana": "West",
    "Nevada": "West", "New Mexico": "West", "Utah": "West", "Wyoming": "West",
    "Alaska": "West", "California": "West", "Hawaii": "West",
    "Oregon": "West", "Washington": "West",
}


# Approximate geographic center of each state as (latitude, longitude) in
# degrees. Used only in robustness.py to measure distances between states
# for the spatial checks (Moran's I neighbors and Conley standard errors).
# Accuracy of about half a degree is enough for that purpose.
STATE_CENTROID = {
    "Alabama": (32.8, -86.8), "Alaska": (64.7, -152.5), "Arizona": (34.3, -111.7),
    "Arkansas": (34.9, -92.4), "California": (37.2, -119.5), "Colorado": (39.0, -105.5),
    "Connecticut": (41.6, -72.7), "Delaware": (39.0, -75.5), "District of Columbia": (38.9, -77.0),
    "Florida": (28.6, -82.4), "Georgia": (32.7, -83.4), "Hawaii": (20.3, -156.4),
    "Idaho": (44.4, -114.6), "Illinois": (40.0, -89.2), "Indiana": (39.9, -86.3),
    "Iowa": (42.1, -93.5), "Kansas": (38.5, -98.4), "Kentucky": (37.5, -85.3),
    "Louisiana": (31.1, -92.0), "Maine": (45.4, -69.2), "Maryland": (39.0, -76.8),
    "Massachusetts": (42.3, -71.8), "Michigan": (44.3, -85.4), "Minnesota": (46.3, -94.3),
    "Mississippi": (32.7, -89.7), "Missouri": (38.4, -92.5), "Montana": (47.0, -109.6),
    "Nebraska": (41.5, -99.8), "Nevada": (39.3, -116.6), "New Hampshire": (43.7, -71.6),
    "New Jersey": (40.2, -74.7), "New Mexico": (34.4, -106.1), "New York": (42.9, -75.5),
    "North Carolina": (35.6, -79.4), "North Dakota": (47.5, -100.5), "Ohio": (40.3, -82.8),
    "Oklahoma": (35.6, -97.5), "Oregon": (43.9, -120.6), "Pennsylvania": (40.9, -77.8),
    "Rhode Island": (41.7, -71.5), "South Carolina": (33.9, -80.9), "South Dakota": (44.4, -100.2),
    "Tennessee": (35.9, -86.4), "Texas": (31.5, -99.3), "Utah": (39.3, -111.7),
    "Vermont": (44.1, -72.7), "Virginia": (37.5, -78.9), "Washington": (47.4, -120.5),
    "West Virginia": (38.6, -80.6), "Wisconsin": (44.6, -89.9), "Wyoming": (43.0, -107.6),
}


def add_census_region(df: pd.DataFrame, state_col: str = "state") -> pd.DataFrame:
    """Return a copy of `df` with a `census_region` column (Northeast,
    Midwest, South or West) looked up from the state-name column."""
    df = df.copy()
    df["census_region"] = df[state_col].map(CENSUS_REGION)
    return df


def add_fips(df: pd.DataFrame, state_col: str = "state") -> pd.DataFrame:
    """Return a copy of `df` with a two-digit `fips` column looked up from
    the state-name column. Names outside the 50 states + DC (e.g. Puerto
    Rico, "United States") get NaN; callers filter those rows out first."""
    df = df.copy()
    df["fips"] = df[state_col].map(STATE_FIPS)
    return df


# --- Race/ethnicity crosswalk ---------------------------------------------

# Canonical categories used in the merged dataset. These follow NCES's
# 8-category scheme because it is the more detailed of the two sources
# (it reports Hispanic as its own group). WONDER labels are mapped onto
# these names, with the definitional difference recorded per row.
CANONICAL_RACE_ETHNICITY = [
    "Total", "White", "Black", "Hispanic", "Asian",
    "Pacific Islander", "American Indian/Alaska Native", "Two or more races",
]

# NCES Table 219.85b column header -> canonical label and definition.
# Per the NCES footnote, every race category except "Hispanic" and "Total"
# counts non-Hispanic persons only.
NCES_RACE_CROSSWALK = {
    "Total": {
        "canonical": "Total",
        "race_definition": "all races/ethnicities combined (per NCES footnote, includes small groups not shown separately)",
        "race_comparable_to_nces": True,
    },
    "White": {
        "canonical": "White",
        "race_definition": "White, non-Hispanic",
        "race_comparable_to_nces": True,
    },
    "Black": {
        "canonical": "Black",
        "race_definition": "Black, non-Hispanic",
        "race_comparable_to_nces": True,
    },
    "Hispanic": {
        "canonical": "Hispanic",
        "race_definition": "Hispanic, any race",
        "race_comparable_to_nces": True,
    },
    "Asian": {
        "canonical": "Asian",
        "race_definition": "Asian, non-Hispanic",
        "race_comparable_to_nces": True,
    },
    "Pacific Islander": {
        "canonical": "Pacific Islander",
        "race_definition": "Native Hawaiian/Pacific Islander, non-Hispanic",
        "race_comparable_to_nces": True,
    },
    "American Indian/Alaska Native": {
        "canonical": "American Indian/Alaska Native",
        "race_definition": "American Indian/Alaska Native, non-Hispanic",
        "race_comparable_to_nces": True,
    },
    "Two or more races": {
        "canonical": "Two or more races",
        "race_definition": "Two or more races, non-Hispanic",
        "race_comparable_to_nces": True,
    },
}

# CDC WONDER "Mother's Single Race 6" label -> canonical label and definition.
# The WONDER query left Mother's Hispanic Origin at "All Origins" (design
# doc section 7.1, point 3), so each category includes Hispanic and
# non-Hispanic mothers; `race_comparable_to_nces` is therefore False for all
# of them. WONDER provides no all-races "Total" row for this query, so there
# is no entry for it here.
WONDER_RACE_CROSSWALK = {
    "White": {
        "canonical": "White",
        "race_definition": "White, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
    "Black or African American": {
        "canonical": "Black",
        "race_definition": "Black, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
    "Asian": {
        "canonical": "Asian",
        "race_definition": "Asian, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
    "Native Hawaiian or Other Pacific Islander": {
        "canonical": "Pacific Islander",
        "race_definition": "NHOPI, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
    "American Indian or Alaska Native": {
        "canonical": "American Indian/Alaska Native",
        "race_definition": "AI/AN, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
    "More than one race": {
        "canonical": "Two or more races",
        "race_definition": "Two or more races, any ethnicity (Hispanic origin not separated)",
        "race_comparable_to_nces": False,
    },
}

# WONDER export rows that hold 0 births and a "Not Available" population for
# every state and year. They are placeholders in WONDER's output format, not
# suppressed data, and are dropped before harmonizing.
WONDER_PLACEHOLDER_CATEGORIES = {"Unknown or Not Stated", "Not Available", "Not Reported"}


def _apply_race_crosswalk(df: pd.DataFrame, race_col: str, crosswalk: dict) -> pd.DataFrame:
    """Copy the source label to `original_category`, then replace
    `race_ethnicity` with the canonical label and add `race_definition` and
    `race_comparable_to_nces` from the crosswalk. An unknown label raises a
    KeyError, so new source categories cannot slip through unmapped."""
    df = df.copy()
    df["original_category"] = df[race_col]
    for out_col, field in [("race_ethnicity", "canonical"),
                           ("race_definition", "race_definition"),
                           ("race_comparable_to_nces", "race_comparable_to_nces")]:
        df[out_col] = df["original_category"].map(lambda r: crosswalk[r][field])
    return df


def harmonize_nces_race(df: pd.DataFrame, race_col: str = "race_ethnicity") -> pd.DataFrame:
    """Map NCES race labels to the canonical categories (see
    NCES_RACE_CROSSWALK), keeping the source label in `original_category`."""
    return _apply_race_crosswalk(df, race_col, NCES_RACE_CROSSWALK)


def harmonize_wonder_race(df: pd.DataFrame, race_col: str = "race_ethnicity") -> pd.DataFrame:
    """Map CDC WONDER race labels to the canonical categories (see
    WONDER_RACE_CROSSWALK), keeping the source label in `original_category`.
    Placeholder rows (WONDER_PLACEHOLDER_CATEGORIES) must be dropped first."""
    return _apply_race_crosswalk(df, race_col, WONDER_RACE_CROSSWALK)


def check_duplicates(df: pd.DataFrame, keys: list[str], label: str) -> None:
    """Raise ValueError if any combination of `keys` appears more than once.

    Called after every load and merge (design doc section 9, point 8). It
    raises instead of warning because a duplicated state/group row would
    be double-counted in every rate computed downstream. `label` names the
    calling step in the error message."""
    dupes = df[df.duplicated(subset=keys, keep=False)]
    if len(dupes):
        raise ValueError(
            f"{label}: {len(dupes)} duplicate rows found on keys {keys}.\n"
            f"{dupes[keys].drop_duplicates().to_string()}"
        )
