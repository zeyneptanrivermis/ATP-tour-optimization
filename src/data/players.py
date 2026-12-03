"""Players that can be studied: in the band at the start of 2025 and not commitment players."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEASON_START = 20241230
COMMITMENT_DATE = 20241111  # rulebook 1.07.C: top 30 on this date are commitment players


def players_in_band(lo: int, hi: int) -> pd.DataFrame:
    r = pd.read_csv(ROOT / "data/raw/sackmann/atp/atp_rankings_20s.csv")
    names = pd.read_csv(ROOT / "data/raw/sackmann/atp/atp_players.csv", low_memory=False)
    commitment = set(r[(r.ranking_date == COMMITMENT_DATE) & (r["rank"] <= 30)].player)
    assert len(commitment) >= 30, "commitment ranking date missing"
    start = r[(r.ranking_date == SEASON_START) & r["rank"].between(lo, hi) & ~r.player.isin(commitment)]
    assert len(start), "season-start ranking date missing"
    out = start.merge(names[["player_id", "name_first", "name_last"]], left_on="player", right_on="player_id")
    return out[["player_id", "name_first", "name_last", "rank"]].sort_values("rank").reset_index(drop=True)
