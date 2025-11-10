"""
Main script to run all predictions
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import LEAGUES, MIN_CONFIDENCE


def run_btts_predictions(league_ids=None):
    """Run BTTS predictions"""
    print("\n" + "="*60)
    print("RUNNING BTTS PREDICTIONS")
    print("="*60)
    
    try:
        from btts.btts_bot_main import main as btts_main
        btts_main()
        print("[OK] BTTS predictions completed")
    except Exception as e:
        print(f"[ERROR] BTTS predictions failed: {e}")


def run_double_chance_predictions(league_ids=None):
    """Run Double Chance predictions"""
    print("\n" + "="*60)
    print("RUNNING DOUBLE CHANCE PREDICTIONS")
    print("="*60)
    
    try:
        from double_chance.doublechance_bot_main import main as dc_main
        dc_main()
        print("[OK] Double Chance predictions completed")
    except Exception as e:
        print(f"[ERROR] Double Chance predictions failed: {e}")


def run_even_odd_predictions(league_ids=None):
    """Run Even/Odd predictions"""
    print("\n" + "="*60)
    print("RUNNING EVEN/ODD PREDICTIONS")
    print("="*60)
    
    try:
        from even_odd.evenodd_bot_main import main as eo_main
        eo_main()
        print("[OK] Even/Odd predictions completed")
    except Exception as e:
        print(f"[ERROR] Even/Odd predictions failed: {e}")


def main():
    """Main prediction orchestrator"""
    parser = argparse.ArgumentParser(description='Football Predict Bot')
    parser.add_argument(
        '--system',
        choices=['btts', 'double_chance', 'even_odd', 'all'],
        default='all',
        help='Prediction system to run'
    )
    parser.add_argument(
        '--leagues',
        type=str,
        help='Comma-separated league IDs (e.g., 39,140,78)'
    )
    
    args = parser.parse_args()
    
    # Parse league IDs
    league_ids = None
    if args.leagues:
        league_ids = [int(lid) for lid in args.leagues.split(',')]
    
    print("\n" + "="*60)
    print("FOOTBALL PREDICT BOT")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"System: {args.system}")
    print(f"Min Confidence: {MIN_CONFIDENCE}")
    
    if league_ids:
        print(f"Leagues: {league_ids}")
    else:
        print(f"Leagues: All configured leagues")
    
    # Run predictions
    if args.system == 'all':
        run_btts_predictions(league_ids)
        run_double_chance_predictions(league_ids)
        run_even_odd_predictions(league_ids)
    elif args.system == 'btts':
        run_btts_predictions(league_ids)
    elif args.system == 'double_chance':
        run_double_chance_predictions(league_ids)
    elif args.system == 'even_odd':
        run_even_odd_predictions(league_ids)
    
    print("\n" + "="*60)
    print("PREDICTIONS COMPLETED")
    print("="*60)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nCheck outputs/ folder for results")


if __name__ == "__main__":
    main()
