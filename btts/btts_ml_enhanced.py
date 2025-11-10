"""BTTS ML Enhanced - Combines Rules + ML"""
from btts_simple_analyzer import BTTSSimpleAnalyzer
from hybrid_predictor import HybridPredictor

class BTTSMLEnhanced:
    def __init__(self, model_path='ml_models'):
        self.rule_analyzer = BTTSSimpleAnalyzer()
        try:
            self.hybrid = HybridPredictor(ml_weight=0.6, rule_weight=0.4, model_path=model_path)
            self.use_ml = True
        except:
            self.use_ml = False
            print("ML not available, using rules only")
    
    def analyze(self, team_a, team_b, h2h_matches, team_a_matches, team_b_matches, match_context=None):
        # Get rule-based prediction
        rule_result = self.rule_analyzer.analyze(team_a, team_b, h2h_matches, 
                                                 team_a_matches, team_b_matches, match_context)
        
        if not self.use_ml:
            return rule_result
        
        # Get ML-enhanced prediction
        ml_pred = self.hybrid.predict_btts(team_a_matches, team_b_matches, 
                                           rule_result['btts_probability'])
        
        # Update result with ensemble
        rule_result['prediction'] = ml_pred['prediction']
        rule_result['btts_probability'] = ml_pred['probability']
        rule_result['confidence_level'] = ml_pred['confidence']
        rule_result['ml_enhanced'] = True
        rule_result['breakdown'] = ml_pred['breakdown']
        
        return rule_result
