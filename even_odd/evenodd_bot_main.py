"""
Even/Odd Goals Prediction Bot - Interactive CLI
Predicts if goals will be Even (0,2,4...) or Odd (1,3,5...)
For: Team A, Team B, and Total Match Goals
ML-ENHANCED with Ensemble Predictions
"""

import sys
from typing import List, Dict
from evenodd_ml_enhanced import EvenOddMLEnhanced

def print_header():
    """Print application header"""
    print("\n" + "="*70)
    print("EVEN/ODD GOALS PREDICTION BOT")
    print("="*70)
    print("\nPredicts: Team A Goals | Team B Goals | Total Match Goals")
    print("Options: Even (0,2,4,6...) or Odd (1,3,5,7...)")
    print("\n" + "="*70 + "\n")

def get_team_names() -> tuple:
    """Get team names from user"""
    print("TEAM INFORMATION")
    print("-" * 70)
    team_a = input("Enter Team A (Home) name: ").strip()
    team_b = input("Enter Team B (Away) name: ").strip()
    print()
    return team_a, team_b

def get_h2h_data() -> List[Dict]:
    """Get head-to-head match data"""
    print("\nHEAD-TO-HEAD MATCHES (Last 5 meetings)")
    print("-" * 70)
    print("Enter full-time scores for their recent meetings")
    print("(At least 3 matches recommended)")
    print()
    
    h2h_matches = []
    match_count = int(input("How many H2H matches to enter? (3-10): "))
    
    for i in range(match_count):
        print(f"\nH2H Match {i+1}:")
        home_goals = int(input(f"  Home team goals: "))
        away_goals = int(input(f"  Away team goals: "))
        
        h2h_matches.append({
            'score': {
                'fulltime': {
                    'home': home_goals,
                    'away': away_goals
                }
            }
        })
    
    return h2h_matches

def get_team_matches(team_name: str, team_id: int) -> List[Dict]:
    """Get recent matches for a team"""
    print(f"\n{team_name.upper()} - RECENT FORM (Last 5 matches)")
    print("-" * 70)
    print("Enter their last 5 matches (most recent first)")
    print()
    
    matches = []
    for i in range(5):
        print(f"\nMatch {i+1}:")
        scored = int(input(f"  Goals scored: "))
        conceded = int(input(f"  Goals conceded: "))
        was_home = input(f"  Home or Away? (h/a): ").lower() == 'h'
        
        if was_home:
            match = {
                'teams': {'home': {'id': team_id}},
                'score': {
                    'fulltime': {
                        'home': scored,
                        'away': conceded
                    }
                }
            }
        else:
            match = {
                'teams': {'home': {'id': 999}},  # Different ID for away
                'score': {
                    'fulltime': {
                        'home': conceded,
                        'away': scored
                    }
                }
            }
        
        matches.append(match)
    
    return matches

def get_match_context() -> Dict:
    """Get match context factors"""
    print("\nMATCH CONTEXT")
    print("-" * 70)
    print("Answer the following questions (y/n):")
    print()
    
    context = {}
    context['is_derby'] = input("Is this a derby/rivalry match? (y/n): ").lower() == 'y'
    context['team_a_fatigue'] = input("Is Team A fatigued (3+ games in 7 days)? (y/n): ").lower() == 'y'
    context['team_b_fatigue'] = input("Is Team B fatigued (3+ games in 7 days)? (y/n): ").lower() == 'y'
    context['must_win'] = input("Is this a must-win situation for either team? (y/n): ").lower() == 'y'
    context['bad_weather'] = input("Are weather conditions poor (rain/snow/wind)? (y/n): ").lower() == 'y'
    context['high_stakes'] = input("Is this a high-stakes match (playoffs/cup final)? (y/n): ").lower() == 'y'
    
    return context

def display_results(result: Dict):
    """Display prediction results in formatted output"""
    team_a = result['team_a']
    team_b = result['team_b']
    
    print("\n" + "="*70)
    print("PREDICTION RESULTS")
    print("="*70)
    print(f"\nMatch: {result['match']}\n")
    
    # Team A Prediction
    team_a_pred = result['team_a_prediction']
    print("-" * 70)
    print(f"{team_a.upper()} GOALS PREDICTION:")
    print(f"  Prediction: {team_a_pred['prediction']}")
    print(f"  Even Probability: {team_a_pred['even_probability']*100:.1f}%")
    print(f"  Odd Probability: {team_a_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {team_a_pred['confidence_level']} ({team_a_pred['confidence_score']*100:.1f}%)")
    
    # Show recent form
    form = team_a_pred['team_form_analysis']
    print(f"\n  Recent Pattern: {form['recent_pattern'].replace('_', ' ').title()}")
    print(f"  Last 5 Goals Scored: {form.get('last_5_scored', [])}")
    print(f"  Avg Goals/Match: {form['avg_goals_scored']:.2f}")
    
    # Team B Prediction
    team_b_pred = result['team_b_prediction']
    print("\n" + "-" * 70)
    print(f"{team_b.upper()} GOALS PREDICTION:")
    print(f"  Prediction: {team_b_pred['prediction']}")
    print(f"  Even Probability: {team_b_pred['even_probability']*100:.1f}%")
    print(f"  Odd Probability: {team_b_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {team_b_pred['confidence_level']} ({team_b_pred['confidence_score']*100:.1f}%)")
    
    # Show recent form
    form = team_b_pred['team_form_analysis']
    print(f"\n  Recent Pattern: {form['recent_pattern'].replace('_', ' ').title()}")
    print(f"  Last 5 Goals Scored: {form.get('last_5_scored', [])}")
    print(f"  Avg Goals/Match: {form['avg_goals_scored']:.2f}")
    
    # Total Match Prediction
    match_pred = result['total_match_prediction']
    print("\n" + "="*70)
    print("TOTAL MATCH GOALS PREDICTION:")
    print("="*70)
    print(f"  Prediction: {match_pred['prediction']}")
    print(f"  Even Probability: {match_pred['even_probability']*100:.1f}%")
    print(f"  Odd Probability: {match_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {match_pred['confidence_level']} ({match_pred['confidence_score']*100:.1f}%)")
    
    # Show H2H info
    h2h = match_pred['h2h_total_analysis']
    print(f"\n  H2H Avg Total Goals: {h2h['avg_total_goals']:.2f}")
    print(f"  H2H Pattern Strength: {h2h['pattern_strength']:.2f}")
    if 'last_5_totals' in h2h:
        print(f"  Last 5 H2H Totals: {h2h['last_5_totals']}")
    
    # Summary recommendations
    print("\n" + "="*70)
    print("BETTING RECOMMENDATIONS:")
    print("="*70)
    
    recommendations = []
    
    # Team A
    if team_a_pred['confidence_level'] in ['High', 'Medium']:
        conf_emoji = "[HIGH]" if team_a_pred['confidence_level'] == 'High' else "[MED]"
        recommendations.append(f"{conf_emoji} {team_a} Goals: {team_a_pred['prediction']}")
    
    # Team B
    if team_b_pred['confidence_level'] in ['High', 'Medium']:
        conf_emoji = "[HIGH]" if team_b_pred['confidence_level'] == 'High' else "[MED]"
        recommendations.append(f"{conf_emoji} {team_b} Goals: {team_b_pred['prediction']}")
    
    # Total Match
    if match_pred['confidence_level'] in ['High', 'Medium']:
        conf_emoji = "[HIGH]" if match_pred['confidence_level'] == 'High' else "[MED]"
        recommendations.append(f"{conf_emoji} Total Goals: {match_pred['prediction']}")
    
    if recommendations:
        for rec in recommendations:
            print(f"  {rec}")
    else:
        print("  [LOW CONFIDENCE] All predictions have low confidence.")
        print("  Recommendation: Skip this match or wait for more data.")
    
    print("\n" + "="*70)
    print("\nNote: High confidence = 70%+, Medium = 60-70%, Low = <60%")
    print("'Lean' predictions indicate close probabilities (35-65% range)")
    print("="*70 + "\n")

def main():
    """Main application loop"""
    print_header()
    
    # Initialize ML-Enhanced analyzer
    analyzer = EvenOddMLEnhanced()
    
    while True:
        try:
            # Get input data
            team_a, team_b = get_team_names()
            
            if not team_a or not team_b:
                print("Error: Please enter both team names.")
                continue
            
            h2h_matches = get_h2h_data()
            team_a_matches = get_team_matches(team_a, team_id=1)
            team_b_matches = get_team_matches(team_b, team_id=2)
            match_context = get_match_context()
            
            # Make prediction with ML-Enhanced analyzer
            print("\n" + "="*70)
            print("ANALYZING DATA WITH ML + RULES ENSEMBLE...")
            print("="*70)
            
            result = analyzer.analyze(
                team_a, team_b,
                h2h_matches,
                team_a_matches,
                team_b_matches
            )
            
            # Display results
            display_results(result)
            
            # Ask if user wants another prediction
            another = input("\nMake another prediction? (y/n): ").lower()
            if another != 'y':
                print("\nThank you for using Even/Odd Prediction Bot!")
                print("Good luck with your bets!\n")
                break
            
            print("\n")
            
        except KeyboardInterrupt:
            print("\n\nExiting... Thank you for using Even/Odd Prediction Bot!\n")
            sys.exit(0)
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again with valid input.\n")
            continue

if __name__ == "__main__":
    main()
