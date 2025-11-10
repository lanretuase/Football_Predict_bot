"""
Both Teams To Score (BTTS) Prediction Bot - Interactive CLI
Predicts if both teams will score (YES/NO)
ML-ENHANCED with Ensemble Predictions
"""

import sys
from typing import List, Dict
from btts_ml_enhanced import BTTSMLEnhanced

def print_header():
    """Print application header"""
    print("\n" + "="*70)
    print("BOTH TEAMS TO SCORE (BTTS) PREDICTION BOT")
    print("="*70)
    print("\nPredicts: YES (both score) or NO (one/both don't score)\n")

def get_team_names():
    """Get team names from user"""
    print("Enter team names:")
    team_a = input("Team A (Home): ").strip()
    team_b = input("Team B (Away): ").strip()
    
    if not team_a or not team_b:
        print("[ERROR] Both team names required!")
        sys.exit(1)
    
    return team_a, team_b

def get_h2h_data():
    """Get H2H match data from user"""
    print(f"\n--- Head-to-Head Matches ---")
    print("Enter at least 3 H2H matches (Team A vs Team B)")
    print("Type 'done' when finished\n")
    
    matches = []
    while True:
        home_goals = input(f"Match {len(matches)+1} - Home goals (or 'done'): ").strip()
        
        if home_goals.lower() == 'done':
            if len(matches) < 3:
                print(f"[ERROR] Need at least 3 H2H matches. You have {len(matches)}.")
                continue
            break
        
        try:
            home = int(home_goals)
            away = int(input(f"Match {len(matches)+1} - Away goals: ").strip())
            matches.append({'home': home, 'away': away})
            
            # Show BTTS status
            btts = "✓ YES" if home > 0 and away > 0 else "✗ NO"
            print(f"  → {home}-{away} [BTTS: {btts}]")
        except ValueError:
            print("[ERROR] Please enter valid numbers!")
    
    return matches

def get_team_form(team_name: str):
    """Get team recent form"""
    print(f"\n--- {team_name} Recent Form ---")
    print("Enter at least 5 recent matches")
    print("Type 'done' when finished\n")
    
    matches = []
    while True:
        scored_input = input(f"Match {len(matches)+1} - Goals scored (or 'done'): ").strip()
        
        if scored_input.lower() == 'done':
            if len(matches) < 5:
                print(f"[ERROR] Need at least 5 matches. You have {len(matches)}.")
                continue
            break
        
        try:
            scored = int(scored_input)
            conceded = int(input(f"Match {len(matches)+1} - Goals conceded: ").strip())
            
            venue = input(f"Match {len(matches)+1} - Venue (h/a): ").strip().lower()
            was_home = venue == 'h'
            
            matches.append({
                'scored': scored,
                'conceded': conceded,
                'was_home': was_home
            })
            
            # Show BTTS status
            btts = "✓ BTTS" if scored > 0 and conceded > 0 else "✗ No BTTS"
            venue_str = "Home" if was_home else "Away"
            print(f"  → Scored {scored}, Conceded {conceded} ({venue_str}) [{btts}]")
        except ValueError:
            print("[ERROR] Please enter valid numbers!")
    
    return matches

def get_match_context():
    """Get match context from user"""
    print("\n--- Match Context (optional) ---")
    
    context = {}
    
    derby = input("Is this a derby/rivalry match? (y/n): ").strip().lower()
    context['is_derby'] = derby == 'y'
    
    stakes = input("High stakes match (cup final, playoffs)? (y/n): ").strip().lower()
    context['high_stakes'] = stakes == 'y'
    
    weather = input("Bad weather expected? (y/n): ").strip().lower()
    context['bad_weather'] = weather == 'y'
    
    fatigue = input("Teams fatigued (3+ games in 7 days)? (y/n): ").strip().lower()
    context['fatigue'] = fatigue == 'y'
    
    return context

def display_result(result: Dict):
    """Display prediction result"""
    print("\n" + "="*70)
    print(f"BTTS PREDICTION: {result['match']}")
    print("="*70)
    
    # Main prediction
    prediction_symbol = "✅" if result['prediction'] == "YES" else "❌" if result['prediction'] == "NO" else "❓"
    print(f"\n{prediction_symbol} PREDICTION: {result['prediction']}")
    print(f"   BTTS Probability: {result['btts_probability']*100:.1f}%")
    print(f"   No BTTS Probability: {result['no_btts_probability']*100:.1f}%")
    print(f"   Confidence: {result['confidence_level']}")
    
    # H2H Analysis
    h2h = result['h2h_analysis']
    print(f"\n--- Head-to-Head Analysis ---")
    print(f"BTTS Rate: {h2h['btts_rate']*100:.1f}% ({h2h['btts_count']}/{h2h['total_matches']} matches)")
    print(f"Avg Goals: Home {h2h['avg_home_goals']:.2f}, Away {h2h['avg_away_goals']:.2f}")
    
    # Team A Analysis
    team_a = result['team_a_analysis']
    print(f"\n--- {result['team_a']} Analysis ---")
    print(f"Scoring Rate: {team_a['scoring_rate']*100:.1f}% (scores in {team_a['scoring_rate']*100:.0f}% of matches)")
    print(f"Conceding Rate: {team_a['conceding_rate']*100:.1f}%")
    print(f"Avg Scored: {team_a['avg_scored']:.2f} | Avg Conceded: {team_a['avg_conceded']:.2f}")
    print(f"BTTS in their matches: {team_a['btts_rate_in_matches']*100:.1f}%")
    
    # Team B Analysis
    team_b = result['team_b_analysis']
    print(f"\n--- {result['team_b']} Analysis ---")
    print(f"Scoring Rate: {team_b['scoring_rate']*100:.1f}%")
    print(f"Conceding Rate: {team_b['conceding_rate']*100:.1f}%")
    print(f"Avg Scored: {team_b['avg_scored']:.2f} | Avg Conceded: {team_b['avg_conceded']:.2f}")
    print(f"BTTS in their matches: {team_b['btts_rate_in_matches']*100:.1f}%")
    
    # Betting Recommendation
    print(f"\n--- Betting Recommendation ---")
    if result['confidence_level'] == 'High':
        print(f"✅ [HIGH CONFIDENCE] Strong {result['prediction']} signal")
        print(f"   Recommended for betting")
    elif result['confidence_level'] == 'Medium':
        print(f"⚠️ [MEDIUM CONFIDENCE] Moderate {result['prediction']} signal")
        print(f"   Use with caution or reduced stake")
    else:
        print(f"❌ [LOW CONFIDENCE] Weak signal")
        print(f"   Recommendation: Skip this match or wait for more data")
    
    print("\n" + "="*70 + "\n")

def main():
    """Main application flow"""
    print_header()
    
    # Get data
    team_a, team_b = get_team_names()
    h2h_matches = get_h2h_data()
    team_a_matches = get_team_form(team_a)
    team_b_matches = get_team_form(team_b)
    match_context = get_match_context()
    
    # Analyze with ML-Enhanced Ensemble
    print("\n[INFO] Analyzing BTTS probability with ML + Rules ensemble...")
    analyzer = BTTSMLEnhanced()
    result = analyzer.analyze(
        team_a=team_a,
        team_b=team_b,
        h2h_matches=h2h_matches,
        team_a_matches=team_a_matches,
        team_b_matches=team_b_matches,
        match_context=match_context
    )
    
    # Display
    display_result(result)
    
    # Continue?
    again = input("Make another prediction? (y/n): ").strip().lower()
    if again == 'y':
        main()
    else:
        print("\n[OK] Thank you for using BTTS Prediction Bot!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[OK] Prediction cancelled. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] {str(e)}")
        sys.exit(1)
