"""
BTTS Prediction Bot - Example Predictions
Demonstrates the BTTS prediction system with sample data
"""

from typing import Dict
from btts_simple_analyzer import BTTSSimpleAnalyzer

def print_header():
    print("\n" + "="*70)
    print("BTTS PREDICTION BOT - EXAMPLE PREDICTIONS")
    print("="*70)
    print()

def example_1():
    """Example 1: High-scoring teams - Liverpool vs Manchester City"""
    print("\n" + "="*70)
    print("EXAMPLE 1: HIGH-SCORING TEAMS")
    print("="*70)
    
    # H2H matches - both teams usually score
    h2h = [
        {'home': 3, 'away': 1},  # BTTS YES
        {'home': 1, 'away': 1},  # BTTS YES
        {'home': 2, 'away': 2},  # BTTS YES
        {'home': 4, 'away': 1},  # BTTS YES
        {'home': 1, 'away': 2},  # BTTS YES
    ]
    
    # Liverpool form - attacks well, concedes occasionally
    liverpool = [
        {'scored': 3, 'conceded': 1, 'was_home': True},
        {'scored': 2, 'conceded': 0, 'was_home': False},
        {'scored': 4, 'conceded': 2, 'was_home': True},
        {'scored': 2, 'conceded': 1, 'was_home': False},
        {'scored': 3, 'conceded': 1, 'was_home': True},
    ]
    
    # Man City form - attacks well, solid but not perfect defense
    man_city = [
        {'scored': 3, 'conceded': 0, 'was_home': True},
        {'scored': 2, 'conceded': 1, 'was_home': False},
        {'scored': 5, 'conceded': 1, 'was_home': True},
        {'scored': 1, 'conceded': 1, 'was_home': False},
        {'scored': 2, 'conceded': 0, 'was_home': True},
    ]
    
    # Context
    context = {
        'is_derby': False,
        'high_stakes': True,  # Title race
        'bad_weather': False,
        'fatigue': False
    }
    
    # Analyze
    analyzer = BTTSSimpleAnalyzer()
    result = analyzer.analyze(
        team_a="Liverpool",
        team_b="Manchester City",
        h2h_matches=h2h,
        team_a_matches=liverpool,
        team_b_matches=man_city,
        match_context=context
    )
    
    display_result(result)

def example_2():
    """Example 2: Defensive match - Atletico Madrid vs Inter Milan"""
    print("\n" + "="*70)
    print("EXAMPLE 2: DEFENSIVE TEAMS")
    print("="*70)
    
    # H2H - Low-scoring, defensive battles
    h2h = [
        {'home': 1, 'away': 0},  # BTTS NO
        {'home': 0, 'away': 0},  # BTTS NO
        {'home': 1, 'away': 1},  # BTTS YES
        {'home': 2, 'away': 0},  # BTTS NO
        {'home': 0, 'away': 1},  # BTTS NO
    ]
    
    # Atletico Madrid - Defensive, grinding wins
    atletico = [
        {'scored': 1, 'conceded': 0, 'was_home': True},
        {'scored': 0, 'conceded': 0, 'was_home': False},
        {'scored': 2, 'conceded': 1, 'was_home': True},
        {'scored': 1, 'conceded': 0, 'was_home': True},
        {'scored': 0, 'conceded': 1, 'was_home': False},
    ]
    
    # Inter Milan - Also defensive
    inter = [
        {'scored': 1, 'conceded': 0, 'was_home': True},
        {'scored': 2, 'conceded': 0, 'was_home': True},
        {'scored': 0, 'conceded': 0, 'was_home': False},
        {'scored': 1, 'conceded': 1, 'was_home': False},
        {'scored': 2, 'conceded': 0, 'was_home': True},
    ]
    
    context = {
        'is_derby': False,
        'high_stakes': True,  # Champions League
        'bad_weather': False,
        'fatigue': False
    }
    
    analyzer = BTTSSimpleAnalyzer()
    result = analyzer.analyze(
        team_a="Atletico Madrid",
        team_b="Inter Milan",
        h2h_matches=h2h,
        team_a_matches=atletico,
        team_b_matches=inter,
        match_context=context
    )
    
    display_result(result)

def example_3():
    """Example 3: One strong, one weak - Bayern vs weak opponent"""
    print("\n" + "="*70)
    print("EXAMPLE 3: MISMATCHED TEAMS")
    print("="*70)
    
    # H2H - Bayern dominates
    h2h = [
        {'home': 5, 'away': 1},  # BTTS YES
        {'home': 3, 'away': 0},  # BTTS NO
        {'home': 4, 'away': 2},  # BTTS YES
        {'home': 6, 'away': 0},  # BTTS NO
    ]
    
    # Bayern - Strong attack, sometimes concedes
    bayern = [
        {'scored': 4, 'conceded': 1, 'was_home': True},
        {'scored': 3, 'conceded': 0, 'was_home': True},
        {'scored': 2, 'conceded': 1, 'was_home': False},
        {'scored': 5, 'conceded': 2, 'was_home': True},
        {'scored': 3, 'conceded': 1, 'was_home': False},
    ]
    
    # Weaker team - Struggles to score
    opponent = [
        {'scored': 1, 'conceded': 2, 'was_home': True},
        {'scored': 0, 'conceded': 3, 'was_home': False},
        {'scored': 1, 'conceded': 1, 'was_home': True},
        {'scored': 0, 'conceded': 2, 'was_home': False},
        {'scored': 1, 'conceded': 4, 'was_home': True},
    ]
    
    context = {
        'is_derby': False,
        'high_stakes': False,
        'bad_weather': False,
        'fatigue': False
    }
    
    analyzer = BTTSSimpleAnalyzer()
    result = analyzer.analyze(
        team_a="Bayern Munich",
        team_b="Opponent Team",
        h2h_matches=h2h,
        team_a_matches=bayern,
        team_b_matches=opponent,
        match_context=context
    )
    
    display_result(result)

def display_result(result: Dict):
    """Display prediction result (simplified)"""
    prediction_symbol = "[YES]" if result['prediction'] == "YES" else "[NO]" if result['prediction'] == "NO" else "[?]"
    
    print(f"\nMatch: {result['match']}")
    print("-" * 70)
    print(f"\n{prediction_symbol} PREDICTION: {result['prediction']}")
    print(f"  BTTS Probability: {result['btts_probability']*100:.1f}%")
    print(f"  No BTTS Probability: {result['no_btts_probability']*100:.1f}%")
    print(f"  Confidence: {result['confidence_level']}")
    
    print(f"\nFactors:")
    print(f"  H2H BTTS Rate: {result['factors']['h2h_btts_rate']*100:.1f}%")
    print(f"  {result['team_a']} scoring: {result['factors']['team_a_scoring_rate']*100:.1f}%")
    print(f"  {result['team_b']} scoring: {result['factors']['team_b_scoring_rate']*100:.1f}%")
    print(f"  {result['team_a']} conceding: {result['factors']['team_a_conceding_rate']*100:.1f}%")
    print(f"  {result['team_b']} conceding: {result['factors']['team_b_conceding_rate']*100:.1f}%")
    
    print("\n" + "="*70)

def main():
    """Run all examples"""
    print_header()
    
    print("\n==> Running BTTS Prediction Examples...\n")
    
    # Run examples
    example_1()  # High-scoring
    example_2()  # Defensive
    example_3()  # Mismatched
    
    print("\n[OK] Examples completed! Try running btts_bot_main.py for interactive mode.")

if __name__ == "__main__":
    main()
