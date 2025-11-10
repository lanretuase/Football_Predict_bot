"""Even/Odd ML Enhanced - Combines Rules + ML"""
from evenodd_feature_engineer import EvenOddFeatureEngineer
from hybrid_predictor import HybridPredictor

class EvenOddMLEnhanced:
    def __init__(self, model_path='ml_models'):
        self.feature_engineer = EvenOddFeatureEngineer()
        try:
            self.hybrid = HybridPredictor(ml_weight=0.6, rule_weight=0.4, model_path=model_path)
            self.use_ml = True
        except:
            self.use_ml = False
            print("ML not available, using rules only")
    
    def analyze(self, team_a, team_b, h2h_matches, team_a_matches, team_b_matches):
        # Calculate rule-based probability
        team_a_even = sum(1 for m in team_a_matches if (m.get('scored', 0) % 2 == 0)) / len(team_a_matches) if team_a_matches else 0.5
        team_b_even = sum(1 for m in team_b_matches if (m.get('scored', 0) % 2 == 0)) / len(team_b_matches) if team_b_matches else 0.5
        
        # Combined probability
        rule_prob = (team_a_even + team_b_even) / 2
        
        if not self.use_ml:
            return {
                'prediction': 'EVEN' if rule_prob > 0.5 else 'ODD',
                'even_probability': rule_prob,
                'confidence': 'Medium'
            }
        
        # Get ML-enhanced prediction
        ml_pred = self.hybrid.predict_evenodd(team_a_matches, team_b_matches, rule_prob)
        
        # Individual team predictions
        team_a_pred = 'EVEN' if team_a_even > 0.5 else 'ODD'
        team_a_conf = (team_a_even if team_a_even > 0.5 else (1 - team_a_even)) * 100
        
        team_b_pred = 'EVEN' if team_b_even > 0.5 else 'ODD'
        team_b_conf = (team_b_even if team_b_even > 0.5 else (1 - team_b_even)) * 100
        
        return {
            'prediction': ml_pred['prediction'],
            'even_probability': ml_pred['probability'],
            'odd_probability': 1 - ml_pred['probability'],
            'confidence': ml_pred['confidence'],
            'ml_enhanced': True,
            'breakdown': ml_pred['breakdown'],
            'team_a': {'prediction': team_a_pred, 'confidence': team_a_conf, 'name': team_a},
            'team_b': {'prediction': team_b_pred, 'confidence': team_b_conf, 'name': team_b},
            'total': {'prediction': ml_pred['prediction'], 'confidence': ml_pred['confidence']}
        }
