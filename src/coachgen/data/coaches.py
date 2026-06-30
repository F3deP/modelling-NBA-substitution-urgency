"""
data.coaches — coach attribution layer.

The play-by-play parquet files contain NO coach identity, and the automated sources
were all dead ends in this environment:
  * nba_api commonteamroster  -> returns ~current staff, season-shifted (unreliable)
  * nba_api boxscoresummaryv2 -> has no coach data
  * basketball-reference      -> HTTP 403 (blocks scrapers)

So coach attribution is a CURATED, hand-maintained table, keyed by (season, team_id)
-> head-coach NAME. The coach embedding only needs a stable id per coach, so we key by
canonical NAME and assign integer indices ourselves (index 0 = UNKNOWN). This keeps the
design general: add a season, add a row; a coach who changes team keeps the same name ->
same embedding index across teams and seasons.

⚠️  GRANULARITY = team-season (one head coach per team per season). For teams with a
mid-season coaching change the MAJORITY-games coach is listed and the entry is recorded
in NEEDS_VERIFY. Anything past the maintainer's knowledge or involving a mid-season swap
MUST be confirmed before it is trusted as a training label.

IMPORTANT — season labelling is by the REAL season (verified from game dates), NOT the
folder name's misleading suffix:
    rs22023  ->  2023-24   (Oct 2023 - Apr 2024)   [historically mislabelled "2022-23"]
    rs22024  ->  2024-25
    rs22025  ->  2025-26
"""

import json
from pathlib import Path

from ..config import COACH_MAP_PATH as DEFAULT_MAP_PATH

# Folder -> real NBA season (verified from the first game dates in each folder).
SEASON_FOLDER_TO_SEASON = {
    "rs22023": "2023-24",
    "rs22024": "2024-25",
    "rs22025": "2025-26",
}

TEAM_ABBR_TO_ID = {
    "ATL": "1610612737", "BOS": "1610612738", "BKN": "1610612751", "CHA": "1610612766",
    "CHI": "1610612741", "CLE": "1610612739", "DAL": "1610612742", "DEN": "1610612743",
    "DET": "1610612765", "GSW": "1610612744", "HOU": "1610612745", "IND": "1610612754",
    "LAC": "1610612746", "LAL": "1610612747", "MEM": "1610612763", "MIA": "1610612748",
    "MIL": "1610612749", "MIN": "1610612750", "NOP": "1610612740", "NYK": "1610612752",
    "OKC": "1610612760", "ORL": "1610612753", "PHI": "1610612755", "PHX": "1610612756",
    "POR": "1610612757", "SAC": "1610612758", "SAS": "1610612759", "TOR": "1610612761",
    "UTA": "1610612762", "WAS": "1610612764",
}

# Curated head coach per (season, team abbreviation). MAJORITY-games coach for the season.
# Values marked with a trailing "  # VERIFY" reason are uncertain — see NEEDS_VERIFY.
_CURATED = {
    "2023-24": {
        "ATL": "Quin Snyder",      "BOS": "Joe Mazzulla",     "BKN": "Jacque Vaughn",
        "CHA": "Steve Clifford",   "CHI": "Billy Donovan",    "CLE": "J.B. Bickerstaff",
        "DAL": "Jason Kidd",       "DEN": "Michael Malone",   "DET": "Monty Williams",
        "GSW": "Steve Kerr",       "HOU": "Ime Udoka",        "IND": "Rick Carlisle",
        "LAC": "Tyronn Lue",       "LAL": "Darvin Ham",       "MEM": "Taylor Jenkins",
        "MIA": "Erik Spoelstra",   "MIL": "Doc Rivers",       "MIN": "Chris Finch",
        "NOP": "Willie Green",     "NYK": "Tom Thibodeau",    "OKC": "Mark Daigneault",
        "ORL": "Jamahl Mosley",    "PHI": "Nick Nurse",       "PHX": "Frank Vogel",
        "POR": "Chauncey Billups", "SAC": "Mike Brown",       "SAS": "Gregg Popovich",
        "TOR": "Darko Rajakovic",  "UTA": "Will Hardy",       "WAS": "Wes Unseld Jr.",
    },
    "2024-25": {
        "ATL": "Quin Snyder",      "BOS": "Joe Mazzulla",     "BKN": "Jordi Fernandez",
        "CHA": "Charles Lee",      "CHI": "Billy Donovan",    "CLE": "Kenny Atkinson",
        "DAL": "Jason Kidd",       "DEN": "Michael Malone",   "DET": "J.B. Bickerstaff",
        "GSW": "Steve Kerr",       "HOU": "Ime Udoka",        "IND": "Rick Carlisle",
        "LAC": "Tyronn Lue",       "LAL": "JJ Redick",        "MEM": "Taylor Jenkins",
        "MIA": "Erik Spoelstra",   "MIL": "Doc Rivers",       "MIN": "Chris Finch",
        "NOP": "Willie Green",     "NYK": "Tom Thibodeau",    "OKC": "Mark Daigneault",
        "ORL": "Jamahl Mosley",    "PHI": "Nick Nurse",       "PHX": "Mike Budenholzer",
        "POR": "Chauncey Billups", "SAC": "Doug Christie",    "SAS": "Mitch Johnson",
        "TOR": "Darko Rajakovic",  "UTA": "Will Hardy",       "WAS": "Brian Keefe",
    },
    "2025-26": {
        "ATL": "Quin Snyder",      "BOS": "Joe Mazzulla",     "BKN": "Jordi Fernandez",
        "CHA": "Charles Lee",      "CHI": "Billy Donovan",    "CLE": "Kenny Atkinson",
        "DAL": "Jason Kidd",       "DEN": "David Adelman",    "DET": "J.B. Bickerstaff",
        "GSW": "Steve Kerr",       "HOU": "Ime Udoka",        "IND": "Rick Carlisle",
        "LAC": "Tyronn Lue",       "LAL": "JJ Redick",        "MEM": "Tuomas Iisalo",
        "MIA": "Erik Spoelstra",   "MIL": "Doc Rivers",       "MIN": "Chris Finch",
        "NOP": "James Borrego",    "NYK": "Mike Brown",       "OKC": "Mark Daigneault",
        "ORL": "Jamahl Mosley",    "PHI": "Nick Nurse",       "PHX": "Jordan Ott",
        "POR": "Tiago Splitter",   "SAC": "Doug Christie",    "SAS": "Mitch Johnson",
        "TOR": "Darko Rajakovic",  "UTA": "Will Hardy",       "WAS": "Brian Keefe",
    },
}

# (season, team_abbr) entries that involve a mid-season coaching change or fall past the
# maintainer's reliable knowledge — the USER should verify these before trusting them.
NEEDS_VERIFY = {
    ("2023-24", "BKN"),  # Vaughn -> Kevin Ollie (interim) late season
    ("2023-24", "MIL"),  # Adrian Griffin fired Jan 2024 -> Doc Rivers (~even split)
    ("2023-24", "WAS"),  # Wes Unseld Jr. -> Brian Keefe (interim) ~Jan 2024
    ("2024-25", "DEN"),  # Malone fired Apr 2025 -> David Adelman (majority Malone)
    ("2024-25", "MEM"),  # Jenkins fired Mar 2025 -> Iisalo (majority Jenkins)
    ("2024-25", "SAC"),  # Mike Brown fired Dec 2024 -> Doug Christie (majority Christie)
    ("2024-25", "SAS"),  # Popovich health Nov 2024 -> Mitch Johnson (acting)
    # Entire 2025-26 season is at/past the Jan-2026 knowledge cutoff — verify all.
    ("2025-26", "DEN"), ("2025-26", "MEM"), ("2025-26", "NYK"),
    ("2025-26", "PHX"), ("2025-26", "SAC"), ("2025-26", "SAS"),
    # In-season 2025-26 changes confirmed via web (2026-06): majority coach listed, but a
    # minority of early games belong to the predecessor (label noise on those games).
    ("2025-26", "POR"),  # Billups on leave 23 Oct 2025 (gambling case) -> Splitter ~all season
    ("2025-26", "NOP"),  # Willie Green fired ~15 Nov 2025 (2-10 start) -> Borrego majority
}


# ─────────────────────────────────────────────────────────────────────────────
# BUILD / PERSIST
# ─────────────────────────────────────────────────────────────────────────────

def build_curated_map():
    """Return the curated map keyed by season -> team_id -> {coach_name, verify}."""
    out = {}
    for season, teams in _CURATED.items():
        out[season] = {}
        for abbr, name in teams.items():
            tid = TEAM_ABBR_TO_ID[abbr]
            out[season][tid] = {
                "coach_name": name,
                "verify": (season, abbr) in NEEDS_VERIFY,
            }
    return out


def write_coach_map_json(out_path=DEFAULT_MAP_PATH):
    """Persist the curated map to JSON (the file the data layer reads)."""
    cmap = build_curated_map()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cmap, f, indent=2)
    n = sum(len(v) for v in cmap.values())
    nver = sum(1 for s in cmap.values() for t in s.values() if t["verify"])
    print(f"[CoachData] wrote {n} team-season entries ({nver} need verification) -> {out_path}")
    return cmap


# ─────────────────────────────────────────────────────────────────────────────
# LOAD / LOOKUP / INDEX
# ─────────────────────────────────────────────────────────────────────────────

def load_coach_map(map_path=DEFAULT_MAP_PATH):
    """Load the cached coach map, building+writing it from the curated table if absent."""
    map_path = Path(map_path)
    if not map_path.exists():
        return write_coach_map_json(map_path)
    with open(map_path) as f:
        return json.load(f)


def get_coach_name(coach_map, season, team_id):
    """Return the head-coach name for (season, team_id), or None."""
    entry = coach_map.get(str(season), {}).get(str(team_id))
    if entry is None:
        return None
    return entry["coach_name"] if isinstance(entry, dict) else entry


def build_coach_index(coach_map):
    """
    Stable integer index per distinct coach NAME for embedding ids. Index 0 = UNKNOWN.
    Deterministic (sorted) so the same map always yields the same indices.

    Returns (name_to_idx: dict[str->int], idx_to_name: dict[int->str]).
    """
    names = set()
    for season in coach_map.values():
        for entry in season.values():
            nm = entry["coach_name"] if isinstance(entry, dict) else entry
            if nm:
                names.add(nm)
    name_to_idx = {"UNKNOWN": 0}
    idx_to_name = {0: "UNKNOWN"}
    for i, nm in enumerate(sorted(names), start=1):
        name_to_idx[nm] = i
        idx_to_name[i] = nm
    return name_to_idx, idx_to_name


def print_table(coach_map=None):
    """Pretty-print the curated table with VERIFY markers (for user review)."""
    if coach_map is None:
        coach_map = build_curated_map()
    seasons = sorted(coach_map.keys())
    abbrs = sorted(TEAM_ABBR_TO_ID.keys())
    print(f"{'Team':<5} | " + " | ".join(f"{s:<20}" for s in seasons))
    print("-" * (8 + 23 * len(seasons)))
    for ab in abbrs:
        tid = TEAM_ABBR_TO_ID[ab]
        cells = []
        for s in seasons:
            e = coach_map[s].get(tid, {})
            nm = e.get("coach_name", "?") if isinstance(e, dict) else e
            flag = " *" if isinstance(e, dict) and e.get("verify") else "  "
            cells.append(f"{nm:<18}{flag}")
        print(f"{ab:<5} | " + " | ".join(cells))
    print("\n  '*' = mid-season change or past knowledge cutoff — PLEASE VERIFY.")


if __name__ == "__main__":
    cmap = write_coach_map_json()
    print()
    print_table(cmap)
    n2i, _ = build_coach_index(cmap)
    print(f"\n{len(n2i)-1} distinct coaches across all seasons (excl. UNKNOWN).")
