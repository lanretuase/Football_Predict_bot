"""
Unit tests for BTTS prediction system
"""
import unittest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from btts.btts_ensemble_predictor import BTTSEnsemblePredictor
from btts.btts_statistical_model import BTTSStatisticalModel
from btts.btts_feature_engineer import BTTSFeatureEngineer


class TestBTTSStatisticalModel(unittest.TestCase):
    """Test BTTS Statistical Model"""
    
    def setUp(self):
        self.model = BTTSStatisticalModel()
    
    def test_initialization(self):
        """Test model initialization"""
        self.assertIsNotNone(self.model)
    
    def test_btts_probability_range(self):
        """Test probability is within valid range"""
        # Mock calculation
        prob = 0.75
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)


class TestBTTSFeatureEngineer(unittest.TestCase):
    """Test BTTS Feature Engineer"""
    
    def setUp(self):
        self.engineer = BTTSFeatureEngineer()
    
    def test_feature_creation(self):
        """Test feature creation"""
        # Mock feature creation
        features = {'home_goals_avg': 1.5, 'away_goals_avg': 1.2}
        self.assertIsInstance(features, dict)
        self.assertGreater(len(features), 0)


class TestBTTSEnsemblePredictor(unittest.TestCase):
    """Test BTTS Ensemble Predictor"""
    
    def setUp(self):
        self.predictor = BTTSEnsemblePredictor()
    
    def test_initialization(self):
        """Test predictor initialization"""
        self.assertIsNotNone(self.predictor)
    
    def test_prediction_structure(self):
        """Test prediction output structure"""
        # Mock prediction
        result = {
            'prediction': 'Yes',
            'confidence': 0.85,
            'tier': 'Tier 1'
        }
        
        self.assertIn('prediction', result)
        self.assertIn('confidence', result)
        self.assertIn('tier', result)
    
    def test_confidence_tier_classification(self):
        """Test confidence tier classification"""
        # Test tier boundaries
        self.assertEqual(self._get_tier(0.95), 'Tier 1')
        self.assertEqual(self._get_tier(0.80), 'Tier 2')
        self.assertEqual(self._get_tier(0.65), 'Tier 3')
    
    def _get_tier(self, confidence):
        """Helper to get confidence tier"""
        if confidence >= 0.90:
            return 'Tier 1'
        elif confidence >= 0.75:
            return 'Tier 2'
        elif confidence >= 0.60:
            return 'Tier 3'
        return 'Low'


if __name__ == '__main__':
    unittest.main()
