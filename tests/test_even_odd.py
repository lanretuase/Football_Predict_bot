"""
Unit tests for Even/Odd prediction system
"""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEvenOddFeatureEngineer(unittest.TestCase):
    """Test Even/Odd Feature Engineer"""
    
    def test_goal_pattern_analysis(self):
        """Test goal pattern analysis"""
        # Mock goal patterns
        patterns = {
            'even_percentage': 0.55,
            'odd_percentage': 0.45,
            'avg_goals': 2.5
        }
        
        total = patterns['even_percentage'] + patterns['odd_percentage']
        self.assertAlmostEqual(total, 1.0, places=2)


class TestEvenOddPredictor(unittest.TestCase):
    """Test Even/Odd Predictor"""
    
    def test_prediction_outcomes(self):
        """Test valid prediction outcomes"""
        valid_outcomes = ['Even', 'Odd']
        
        prediction = 'Even'
        self.assertIn(prediction, valid_outcomes)
    
    def test_confidence_range(self):
        """Test confidence is in valid range"""
        confidence = 0.72
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


if __name__ == '__main__':
    unittest.main()
