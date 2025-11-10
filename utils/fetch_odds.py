import argparse
from datetime import datetime, timedelta
import sqlite3
import pandas as pd
import sys
import os

# Ensure project root is on sys.path so we can import config and core.* when running as a script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import config
from core.database import DatabaseManager
from core.odds_providers.api_football import fetch_odds_for_fixtures


def get_upcoming_fixture_ids_sqlite(db_path: str, days_ahead: int, limit: int) -> list[int]:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT match_id, match_date
            FROM matches
            WHERE datetime(match_date) >= datetime('now')
              AND datetime(match_date) <= datetime('now', ?)
            ORDER BY datetime(match_date) ASC
            LIMIT ?
            """,
            conn,
            params=(f'+{days_ahead} days', limit)
        )
    finally:
        conn.close()

    # match_id may be string; convert to int where possible
    ids = []
    for v in df['match_id'].tolist():
        try:
            ids.append(int(float(v)))
        except Exception:
            # skip non-numeric ids; odds endpoint needs fixture id
            continue
    return ids


def main():
    parser = argparse.ArgumentParser(description='Fetch odds from API-Football for upcoming fixtures and save to DB')
    parser.add_argument('--days', type=int, default=3, help='How many days ahead to fetch odds for')
    parser.add_argument('--limit', type=int, default=500, help='Max fixtures to fetch')
    parser.add_argument('--bookmaker', type=int, default=None, help='Bookmaker ID (e.g., 2=Bet365). 0 picks best across books.')
    args = parser.parse_args()

    if config.DATABASE_TYPE != 'sqlite':
        raise SystemExit('This CLI currently supports sqlite only.')

    bm = args.bookmaker if args.bookmaker is not None else getattr(config, 'API_FOOTBALL_BOOKMAKER', 0)
    fixture_ids = get_upcoming_fixture_ids_sqlite(config.DATABASE_PATH, args.days, args.limit)
    if not fixture_ids:
        print('No suitable fixture ids found (ensure match_id is numeric fixture id)')
        return

    print(f'Fetching odds for {len(fixture_ids)} fixtures (bookmaker={bm})...')
    odds_records = fetch_odds_for_fixtures(fixture_ids, bookmaker_id=bm)
    if not odds_records:
        print('No odds returned.')
        return

    db = DatabaseManager(config)
    ok = db.save_odds(odds_records)
    if ok:
        print(f'Saved {len(odds_records)} odds records')
    else:
        print('Failed to save odds')


if __name__ == '__main__':
    main()
