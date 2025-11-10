"""
Even/Odd Goals Prediction Bot - Example Predictions
Demonstrates the bot with sample data
"""

from typing import Dict
from evenodd_feature_engineer import EvenOddFeatureEngineer

def example_premier_league_match():
    """
    Example: Manchester United vs Liverpool
    Based on hypothetical recent data
    """
    
    print("\n" + "="*70)
    print("EVEN/ODD GOALS PREDICTION BOT - EXAMPLE")
    print("="*70 + "\n")
    
    team_a = "Manchester United"
    team_b = "Liverpool"
    
    # Sample H2H data (last 5 meetings)
    # Format: home goals, away goals
    h2h_matches = [
        {'score': {'fulltime': {'home': 2, 'away': 1}}},  # Total: 3 (odd)
        {'score': {'fulltime': {'home': 0, 'away': 5}}},  # Total: 5 (odd)
        {'score': {'fulltime': {'home': 3, 'away': 2}}},  # Total: 5 (odd)
        {'score': {'fulltime': {'home': 1, 'away': 1}}},  # Total: 2 (even)
        {'score': {'fulltime': {'home': 0, 'away': 2}}},  # Total: 2 (even)
    ]
    
    # Team A (Manchester United) recent matches
    # Most scored odd goals recently: 1, 3, 1, 1, 2
    team_a_matches = [
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 1, 'away': 0}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 1, 'away': 3}}},  # Scored 3 (odd)
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 1, 'away': 1}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 2, 'away': 1}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 2, 'away': 0}}},  # Scored 2 (even)
    ]
    
    # Team B (Liverpool) recent matches
    # Mixed pattern: 2, 1, 3, 2, 2
    team_b_matches = [
        {'teams': {'home': {'id': 2}}, 'score': {'fulltime': {'home': 2, 'away': 0}}},  # Scored 2 (even)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 1, 'away': 1}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 2}}, 'score': {'fulltime': {'home': 3, 'away': 1}}},  # Scored 3 (odd)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 0, 'away': 2}}},  # Scored 2 (even)
        {'teams': {'home': {'id': 2}}, 'score': {'fulltime': {'home': 2, 'away': 1}}},  # Scored 2 (even)
    ]
    
    # Match context
    match_context = {
        'is_derby': False,
        'team_a_fatigue': False,
        'team_b_fatigue': False,
        'must_win': False,
        'bad_weather': False,
        'high_stakes': True  # Big match
    }
    
    # Make prediction
    engineer = EvenOddFeatureEngineer()
    result = engineer.extract_all_features(
        team_a, team_b,
        h2h_matches,
        team_a_matches,
        team_b_matches,
        match_context
    )
    
    # Display results
    display_example_results(result)
    
    return result

def example_tight_match():
    """
    Example: Atletico Madrid vs Real Madrid (Derby)
    Low-scoring, defensive match expected
    """
    
    print("\n" + "="*70)
    print("EXAMPLE 2: DEFENSIVE DERBY MATCH")
    print("="*70 + "\n")
    
    team_a = "Atletico Madrid"
    team_b = "Real Madrid"
    
    # H2H - tight defensive matches
    # Totals: 1, 2, 1, 0, 2 (mostly even, low-scoring)
    h2h_matches = [
        {'score': {'fulltime': {'home': 1, 'away': 0}}},  # Total: 1 (odd)
        {'score': {'fulltime': {'home': 1, 'away': 1}}},  # Total: 2 (even)
        {'score': {'fulltime': {'home': 0, 'away': 1}}},  # Total: 1 (odd)
        {'score': {'fulltime': {'home': 0, 'away': 0}}},  # Total: 0 (even)
        {'score': {'fulltime': {'home': 1, 'away': 1}}},  # Total: 2 (even)
    ]
    
    # Atletico - defensive team, often scores 0, 1, 2 (mostly even/low)
    team_a_matches = [
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 0, 'away': 0}}},  # Scored 0 (even)
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 2, 'away': 0}}},  # Scored 2 (even)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 1, 'away': 1}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 1}}, 'score': {'fulltime': {'home': 1, 'away': 0}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 0, 'away': 0}}},  # Scored 0 (even)
    ]
    
    # Real Madrid - scores more but still controlled: 2, 2, 1, 3, 2
    team_b_matches = [
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 0, 'away': 2}}},  # Scored 2 (even)
        {'teams': {'home': {'id': 2}}, 'score': {'fulltime': {'home': 2, 'away': 0}}},  # Scored 2 (even)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 2, 'away': 1}}},  # Scored 1 (odd)
        {'teams': {'home': {'id': 2}}, 'score': {'fulltime': {'home': 3, 'away': 1}}},  # Scored 3 (odd)
        {'teams': {'home': {'id': 999}}, 'score': {'fulltime': {'home': 0, 'away': 2}}},  # Scored 2 (even)
    ]
    
    # Derby context - tight match
    match_context = {
        'is_derby': True,
        'team_a_fatigue': False,
        'team_b_fatigue': False,
        'must_win': False,
        'bad_weather': False,
        'high_stakes': True
    }
    
    # Make prediction
    engineer = EvenOddFeatureEngineer()
    result = engineer.extract_all_features(
        team_a, team_b,
        h2h_matches,
        team_a_matches,
        team_b_matches,
        match_context
    )
    
    # Display results
    display_example_results(result)
    
    return result

def display_example_results(result: Dict):
    """Display results in concise format"""
    team_a = result['team_a']
    team_b = result['team_b']
    
    team_a_pred = result['team_a_prediction']
    team_b_pred = result['team_b_prediction']
    match_pred = result['total_match_prediction']
    
    print(f"Match: {result['match']}\n")
    
    print("-" * 70)
    print(f"{team_a.upper()} GOALS:")
    print(f"  Prediction: {team_a_pred['prediction']}")
    print(f"  Even: {team_a_pred['even_probability']*100:.1f}% | Odd: {team_a_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {team_a_pred['confidence_level']}")
    
    print(f"\n{team_b.upper()} GOALS:")
    print(f"  Prediction: {team_b_pred['prediction']}")
    print(f"  Even: {team_b_pred['even_probability']*100:.1f}% | Odd: {team_b_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {team_b_pred['confidence_level']}")
    
    print("\nTOTAL MATCH GOALS:")
    print(f"  Prediction: {match_pred['prediction']}")
    print(f"  Even: {match_pred['even_probability']*100:.1f}% | Odd: {match_pred['odd_probability']*100:.1f}%")
    print(f"  Confidence: {match_pred['confidence_level']}")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    print("\n==> Running Even/Odd Prediction Examples...\n")
    
    # Example 1: Normal Premier League match
    example_premier_league_match()
    
    # Example 2: Defensive derby
    example_tight_match()
    
    print("[OK] Examples completed! Try running evenodd_bot_main.py for interactive mode.\n")
