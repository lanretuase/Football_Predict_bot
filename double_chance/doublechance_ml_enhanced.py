"""Double Chance ML Enhanced - Combines Rules + ML"""
from doublechance_analyzer import DoubleChanceAnalyzer
from hybrid_predictor import HybridPredictor

class DoubleChanceMLEnhanced:
    def __init__(self, model_path='ml_models'):
        self.rule_analyzer = DoubleChanceAnalyzer()
        try:
            self.hybrid = HybridPredictor(ml_weight=0.6, rule_weight=0.4, model_path=model_path)
            self.use_ml = True
        except:
            self.use_ml = False
            print("ML not available, using rules only")
    
    def analyze(self, home_team, away_team, h2h_matches, home_matches, away_matches, match_context=None):
        # Get rule-based predictions
        rule_result = self.rule_analyzer.analyze(home_team, away_team, h2h_matches,
                                                 home_matches, away_matches, match_context)
        
        if not self.use_ml:
            return rule_result
        
        # Extract probabilities from rule-based
        rule_prob_1x = rule_result['prediction_1x']['probability']
        rule_prob_x2 = rule_result['prediction_x2']['probability']
        
        # Get ML-enhanced predictions
        ml_pred = self.hybrid.predict_double_chance(home_matches, away_matches,
                                                     rule_prob_1x, rule_prob_x2)
        
        # Update with ensemble predictions
        rule_result['prediction_1x']['probability'] = ml_pred['prediction_1x']['probability']
        rule_result['prediction_1x']['prediction'] = ml_pred['prediction_1x']['prediction']
        rule_result['prediction_1x']['confidence_level'] = ml_pred['prediction_1x']['confidence']
        
        rule_result['prediction_x2']['probability'] = ml_pred['prediction_x2']['probability']
        rule_result['prediction_x2']['prediction'] = ml_pred['prediction_x2']['prediction']
        rule_result['prediction_x2']['confidence_level'] = ml_pred['prediction_x2']['confidence']
        
        rule_result['best_bet'] = {
            'recommendation': ml_pred['best_bet'],
            'probability': ml_pred['best_probability'],
            'reason': f"ML-Enhanced ensemble prediction"
        }
        
        rule_result['ml_enhanced'] = True
        rule_result['breakdown'] = ml_pred['breakdown']
        
        return rule_result
