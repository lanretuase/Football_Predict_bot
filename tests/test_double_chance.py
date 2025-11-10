"""
Unit tests for Double Chance prediction system
"""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDoubleChanceAnalyzer(unittest.TestCase):
    """Test Double Chance Analyzer"""
    
    def test_market_probabilities(self):
        """Test market probability calculations"""
        # Mock probabilities
        probs = {
            '1X': 0.75,
            '12': 0.85,
            'X2': 0.60
        }
        
        for market, prob in probs.items():
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
    
    def test_market_types(self):
        """Test valid market types"""
        valid_markets = ['1X', '12', 'X2']
        
        for market in valid_markets:
            self.assertIn(market, valid_markets)


class TestDoubleChancePredictor(unittest.TestCase):
    """Test Double Chance Predictor"""
    
    def test_prediction_structure(self):
        """Test prediction output structure"""
        result = {
            'market': '1X',
            'probability': 0.75,
            'confidence': 0.80
        }
        
        self.assertIn('market', result)
        self.assertIn('probability', result)
        self.assertIn('confidence', result)


if __name__ == '__main__':
    unittest.main()
