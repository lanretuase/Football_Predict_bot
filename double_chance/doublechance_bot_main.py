"""Double Chance Prediction Bot - CLI Interface
ML-ENHANCED with Ensemble Predictions
"""

from doublechance_ml_enhanced import DoubleChanceMLEnhanced
from doublechance_config import config

class DoubleChanceBotCLI:
    def __init__(self):
        self.analyzer = DoubleChanceMLEnhanced()
    
    def run(self):
        print("\n" + "="*70)
        print("DOUBLE CHANCE PREDICTION BOT - 1X and X2")
        print("="*70 + "\n")
        
        # Get input
        home = input("Home Team: ").strip()
        away = input("Away Team: ").strip()
        
        # Simple example data
        h2h = [
            {'home_score': 2, 'away_score': 1},
            {'home_score': 1, 'away_score': 1},
            {'home_score': 0, 'away_score': 2}
        ]
        
        home_matches = [
            {'scored': 2, 'conceded': 0, 'was_home': True, 'result': 'W'},
            {'scored': 1, 'conceded': 1, 'was_home': True, 'result': 'D'},
            {'scored': 2, 'conceded': 1, 'was_home': False, 'result': 'W'},
            {'scored': 0, 'conceded': 1, 'was_home': True, 'result': 'L'},
            {'scored': 1, 'conceded': 0, 'was_home': False, 'result': 'W'}
        ]
        
        away_matches = [
            {'scored': 1, 'conceded': 2, 'was_home': False, 'result': 'L'},
            {'scored': 0, 'conceded': 0, 'was_home': True, 'result': 'D'},
            {'scored': 2, 'conceded': 1, 'was_home': False, 'result': 'W'},
            {'scored': 1, 'conceded': 1, 'was_home': False, 'result': 'D'},
            {'scored': 0, 'conceded': 2, 'was_home': True, 'result': 'L'}
        ]
        
        # Analyze
        result = self.analyzer.analyze(home, away, h2h, home_matches, away_matches)
        
        # Display
        print("\n" + "="*70)
        print("RESULTS")
        print("="*70)
        
        print(f"\n1X: {result['prediction_1x']['prediction']} "
              f"({result['prediction_1x']['probability']:.1%}) - "
              f"{result['prediction_1x']['confidence_level']}")
        
        print(f"X2: {result['prediction_x2']['prediction']} "
              f"({result['prediction_x2']['probability']:.1%}) - "
              f"{result['prediction_x2']['confidence_level']}")
        
        print(f"\nBEST BET: {result['best_bet']['recommendation']}")
        print(f"Reason: {result['best_bet']['reason']}")

if __name__ == '__main__':
    cli = DoubleChanceBotCLI()
    cli.run()
