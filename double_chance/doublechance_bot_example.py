"""Example: Double Chance Bot Usage"""

from doublechance_analyzer import DoubleChanceAnalyzer

analyzer = DoubleChanceAnalyzer()

# Example: Manchester City vs Newcastle
result = analyzer.analyze(
    home_team="Manchester City",
    away_team="Newcastle United",
    h2h_matches=[
        {'home_score': 3, 'away_score': 1},
        {'home_score': 2, 'away_score': 0},
        {'home_score': 1, 'away_score': 1}
    ],
    home_matches=[
        {'scored': 4, 'conceded': 1, 'was_home': True, 'result': 'W'},
        {'scored': 2, 'conceded': 0, 'was_home': True, 'result': 'W'},
        {'scored': 1, 'conceded': 1, 'was_home': False, 'result': 'D'},
        {'scored': 3, 'conceded': 0, 'was_home': True, 'result': 'W'},
        {'scored': 2, 'conceded': 1, 'was_home': False, 'result': 'W'}
    ],
    away_matches=[
        {'scored': 1, 'conceded': 2, 'was_home': False, 'result': 'L'},
        {'scored': 2, 'conceded': 2, 'was_home': True, 'result': 'D'},
        {'scored': 1, 'conceded': 0, 'was_home': False, 'result': 'W'},
        {'scored': 0, 'conceded': 1, 'was_home': False, 'result': 'L'},
        {'scored': 1, 'conceded': 1, 'was_home': True, 'result': 'D'}
    ],
    match_context={'home_favorite': True}
)

print(f"\n{result['match']}")
print(f"1X: {result['prediction_1x']['prediction']} ({result['prediction_1x']['probability']:.1%})")
print(f"X2: {result['prediction_x2']['prediction']} ({result['prediction_x2']['probability']:.1%})")
print(f"Best: {result['best_bet']['recommendation']} - {result['best_bet']['reason']}")
