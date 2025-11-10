"""
BTTS Ensemble Predictor
Combines Statistical (40%), xG (35%), and ML (25%) models for final predictions
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta
import json
import os

from btts_config import config
from btts_statistical_model import BTTSStatisticalModel, TeamBTTSStats
from btts_xg_model import BTTSXGModel, TeamXGStats
from btts_ml_model import BTTSMLModel, MLFeatures

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class BTTSPrediction:
    """Container for final BTTS prediction"""
    home_team: str
    away_team: str
    league: str
    match_date: datetime
    
    # Final ensemble prediction
    final_probability: float
    final_confidence: float
    recommendation: str  # YES/NO
    confidence_tier: str  # Tier 1/2/3
    
    # Individual model predictions
    statistical_prediction: Dict
    xg_prediction: Dict
    ml_prediction: Dict
    
    # Additional insights
    key_factors: List[str]
    reasoning: str
    risk_assessment: str
    
    # Metadata
    prediction_timestamp: datetime
    data_quality_score: float

class BTTSEnsemblePredictor:
    """
    Main BTTS prediction system combining all three models
    """
    
    def __init__(self):
        # Initialize individual models
        self.statistical_model = BTTSStatisticalModel()
        self.xg_model = BTTSXGModel()
        self.ml_model = BTTSMLModel()
        
        # Performance tracking
        self.prediction_history: List[BTTSPrediction] = []
        self.performance_metrics = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'accuracy_by_tier': {'Tier 1': [], 'Tier 2': [], 'Tier 3': []},
            'model_contributions': {'statistical': [], 'xg': [], 'ml': []}
        }
        
        # Load existing models if available
        self._load_models()
    
    def predict_match_btts(self, home_team: str, away_team: str, league: str,
                          match_date: datetime, match_data: Dict) -> BTTSPrediction:
        """
        Generate comprehensive BTTS prediction for a match
        
        Args:
            home_team: Home team name
            away_team: Away team name
            league: League name
            match_date: Match date
            match_data: Dictionary with team statistics and match context
            
        Returns:
            BTTSPrediction object with complete analysis
        """
        try:
            logger.info(f"🎯 Generating BTTS prediction for {home_team} vs {away_team}")
            
            # Extract team statistics
            home_stats = self._extract_team_stats(home_team, match_data.get('home_team_data', {}))
            away_stats = self._extract_team_stats(away_team, match_data.get('away_team_data', {}))
            
            # Extract xG statistics
            home_xg_stats = self._extract_xg_stats(home_team, match_data.get('home_team_xg', {}))
            away_xg_stats = self._extract_xg_stats(away_team, match_data.get('away_team_xg', {}))
            
            # Create ML features
            ml_features = self._create_ml_features(match_data, league)
            
            # Get individual model predictions
            statistical_pred = self.statistical_model.predict_btts_statistical(
                home_team, away_team, home_stats, away_stats, league)
            
            xg_pred = self.xg_model.predict_btts_xg(
                home_team, away_team, home_xg_stats, away_xg_stats, league)
            
            ml_pred = self.ml_model.predict_btts_ml(ml_features)
            
            # Combine predictions using ensemble weights
            final_probability = self._calculate_ensemble_probability(
                statistical_pred, xg_pred, ml_pred)
            
            # Calculate ensemble confidence
            final_confidence = self._calculate_ensemble_confidence(
                statistical_pred, xg_pred, ml_pred, final_probability)
            
            # Determine confidence tier and recommendation
            confidence_tier = self._get_confidence_tier(final_confidence)
            recommendation = 'YES' if final_probability > 0.65 else 'NO'
            
            # Generate insights and reasoning
            key_factors = self._identify_key_factors(statistical_pred, xg_pred, ml_pred)
            reasoning = self._generate_ensemble_reasoning(
                statistical_pred, xg_pred, ml_pred, final_probability)
            risk_assessment = self._assess_prediction_risk(
                final_probability, final_confidence, match_data)
            
            # Calculate data quality score
            data_quality_score = self._calculate_data_quality(home_stats, away_stats, 
                                                            home_xg_stats, away_xg_stats)
            
            # Create final prediction object
            prediction = BTTSPrediction(
                home_team=home_team,
                away_team=away_team,
                league=league,
                match_date=match_date,
                final_probability=final_probability,
                final_confidence=final_confidence,
                recommendation=recommendation,
                confidence_tier=confidence_tier,
                statistical_prediction=statistical_pred,
                xg_prediction=xg_pred,
                ml_prediction=ml_pred,
                key_factors=key_factors,
                reasoning=reasoning,
                risk_assessment=risk_assessment,
                prediction_timestamp=datetime.now(),
                data_quality_score=data_quality_score
            )
            
            # Store prediction for tracking
            self.prediction_history.append(prediction)
            self.performance_metrics['total_predictions'] += 1
            
            logger.info(f"✅ BTTS prediction complete: {final_probability:.1%} "
                       f"({confidence_tier}, {recommendation})")
            
            return prediction
            
        except Exception as e:
            logger.error(f"❌ Error generating BTTS prediction: {e}")
            # Return default prediction
            return BTTSPrediction(
                home_team=home_team,
                away_team=away_team,
                league=league,
                match_date=match_date,
                final_probability=0.5,
                final_confidence=0.0,
                recommendation='NO',
                confidence_tier='Tier 3',
                statistical_prediction={'error': str(e)},
                xg_prediction={'error': str(e)},
                ml_prediction={'error': str(e)},
                key_factors=['Error in prediction'],
                reasoning=f'Prediction failed: {str(e)}',
                risk_assessment='High risk due to error',
                prediction_timestamp=datetime.now(),
                data_quality_score=0.0
            )
    
    def _calculate_ensemble_probability(self, statistical_pred: Dict, 
                                      xg_pred: Dict, ml_pred: Dict) -> float:
        """Calculate weighted ensemble probability"""
        try:
            # Extract probabilities
            stat_prob = statistical_pred.get('probability', 0.5)
            xg_prob = xg_pred.get('probability', 0.5)
            ml_prob = ml_pred.get('probability', 0.5)
            
            # Apply ensemble weights from config
            ensemble_prob = (
                config.STATISTICAL_WEIGHT * stat_prob +
                config.XG_WEIGHT * xg_prob +
                config.ML_WEIGHT * ml_prob
            )
            
            # Ensure probability is within bounds
            return max(0.01, min(0.99, ensemble_prob))
            
        except Exception as e:
            logger.error(f"Error calculating ensemble probability: {e}")
            return 0.5
    
    def _calculate_ensemble_confidence(self, statistical_pred: Dict, xg_pred: Dict,
                                     ml_pred: Dict, final_probability: float) -> float:
        """Calculate ensemble confidence based on model agreement"""
        try:
            # Extract individual confidences
            confidences = []
            if 'confidence' in statistical_pred:
                confidences.append(statistical_pred['confidence'])
            if 'confidence' in xg_pred:
                confidences.append(xg_pred['confidence'])
            if 'confidence' in ml_pred:
                confidences.append(ml_pred['confidence'])
            
            if not confidences:
                return 0.5
            
            # Base confidence from individual models
            base_confidence = np.mean(confidences)
            
            # Model agreement bonus
            probabilities = [
                statistical_pred.get('probability', 0.5),
                xg_pred.get('probability', 0.5),
                ml_pred.get('probability', 0.5)
            ]
            
            prob_std = np.std(probabilities)
            if prob_std < 0.05:  # High agreement
                base_confidence += 0.10
            elif prob_std < 0.10:  # Moderate agreement
                base_confidence += 0.05
            elif prob_std > 0.20:  # Low agreement
                base_confidence -= 0.10
            
            # Extreme probability bonus (models more confident at extremes)
            if final_probability < 0.2 or final_probability > 0.8:
                base_confidence += 0.05
            
            return max(0.1, min(0.95, base_confidence))
            
        except Exception as e:
            logger.error(f"Error calculating ensemble confidence: {e}")
            return 0.5
    
    def _get_confidence_tier(self, confidence: float) -> str:
        """Determine confidence tier based on threshold"""
        if confidence >= config.TIER_1_CONFIDENCE:
            return 'Tier 1'
        elif confidence >= config.TIER_2_CONFIDENCE:
            return 'Tier 2'
        else:
            return 'Tier 3'
    
    def _identify_key_factors(self, statistical_pred: Dict, xg_pred: Dict, 
                            ml_pred: Dict) -> List[str]:
        """Identify the most important factors driving the prediction"""
        key_factors = []
        
        # Statistical factors
        if statistical_pred.get('combined_average', 0) > 0.7:
            key_factors.append("High historical BTTS rates")
        
        # xG factors
        home_xg = xg_pred.get('home_adj_xg', 0)
        away_xg = xg_pred.get('away_adj_xg', 0)
        if home_xg > 1.5 and away_xg > 1.5:
            key_factors.append("Strong attacking threat from both teams")
        
        # ML factors
        if 'feature_contributions' in ml_pred:
            top_feature = max(ml_pred['feature_contributions'].items(), 
                            key=lambda x: x[1], default=('', 0))
            if top_feature[1] > 0:
                feature_name = top_feature[0].replace('_', ' ').title()
                key_factors.append(f"ML identifies: {feature_name}")
        
        # Model agreement
        probabilities = [
            statistical_pred.get('probability', 0.5),
            xg_pred.get('probability', 0.5),
            ml_pred.get('probability', 0.5)
        ]
        if np.std(probabilities) < 0.05:
            key_factors.append("Strong consensus across all models")
        
        return key_factors[:5]  # Return top 5 factors
    
    def _generate_ensemble_reasoning(self, statistical_pred: Dict, xg_pred: Dict,
                                   ml_pred: Dict, final_probability: float) -> str:
        """Generate comprehensive reasoning for the ensemble prediction"""
        reasoning_parts = []
        
        # Overall assessment
        if final_probability > 0.8:
            reasoning_parts.append("🔥 Very strong BTTS signal across all models")
        elif final_probability > 0.65:
            reasoning_parts.append("✅ Positive BTTS indication from ensemble")
        elif final_probability < 0.35:
            reasoning_parts.append("❌ Models suggest low BTTS probability")
        else:
            reasoning_parts.append("⚖️ Mixed signals from prediction models")
        
        # Individual model contributions
        stat_prob = statistical_pred.get('probability', 0.5)
        xg_prob = xg_pred.get('probability', 0.5)
        ml_prob = ml_pred.get('probability', 0.5)
        
        # Identify strongest model
        model_probs = {'Statistical': stat_prob, 'xG': xg_prob, 'ML': ml_prob}
        strongest_model = max(model_probs.items(), key=lambda x: x[1])
        
        if strongest_model[1] > 0.75:
            reasoning_parts.append(f"💪 {strongest_model[0]} model shows strong confidence")
        
        # Add specific model insights
        if 'reasoning' in statistical_pred and statistical_pred['reasoning']:
            reasoning_parts.append(f"📊 {statistical_pred['reasoning']}")
        
        if 'reasoning' in xg_pred and xg_pred['reasoning']:
            reasoning_parts.append(f"🎯 {xg_pred['reasoning']}")
        
        if 'reasoning' in ml_pred and ml_pred['reasoning']:
            reasoning_parts.append(f"🤖 {ml_pred['reasoning']}")
        
        return " | ".join(reasoning_parts[:4])  # Limit to 4 parts for readability
    
    def _assess_prediction_risk(self, probability: float, confidence: float,
                              match_data: Dict) -> str:
        """Assess the risk level of the prediction"""
        risk_factors = []
        
        # Confidence-based risk
        if confidence < 0.6:
            risk_factors.append("Low model confidence")
        
        # Data quality risk
        data_quality = self._calculate_data_quality(
            match_data.get('home_team_data', {}),
            match_data.get('away_team_data', {}),
            match_data.get('home_team_xg', {}),
            match_data.get('away_team_xg', {})
        )
        
        if data_quality < 0.7:
            risk_factors.append("Limited historical data")
        
        # Match context risks
        if match_data.get('weather_impact', 0) < -0.1:
            risk_factors.append("Adverse weather conditions")
        
        if match_data.get('key_players_missing', 0) > 2:
            risk_factors.append("Key player absences")
        
        # Determine overall risk level
        if len(risk_factors) == 0:
            return "Low risk - High confidence prediction"
        elif len(risk_factors) <= 2:
            return f"Medium risk - {', '.join(risk_factors)}"
        else:
            return f"High risk - Multiple concerns: {', '.join(risk_factors[:3])}"
    
    def _extract_team_stats(self, team_name: str, team_data: Dict) -> TeamBTTSStats:
        """Extract team BTTS statistics from data"""
        stats = TeamBTTSStats(team_name)
        
        # Map data to stats object
        stats.btts_rate_l6 = team_data.get('btts_rate_l6', 0.0)
        stats.btts_rate_l10 = team_data.get('btts_rate_l10', 0.0)
        stats.btts_rate_l20 = team_data.get('btts_rate_l20', 0.0)
        stats.btts_rate_home = team_data.get('btts_rate_home', 0.0)
        stats.btts_rate_away = team_data.get('btts_rate_away', 0.0)
        stats.goals_scored_avg = team_data.get('goals_scored_avg', 0.0)
        stats.goals_conceded_avg = team_data.get('goals_conceded_avg', 0.0)
        stats.clean_sheet_rate = team_data.get('clean_sheet_rate', 0.0)
        stats.matches_played = team_data.get('matches_played', 0)
        
        return stats
    
    def _extract_xg_stats(self, team_name: str, xg_data: Dict) -> TeamXGStats:
        """Extract team xG statistics from data"""
        stats = TeamXGStats(team_name)
        
        stats.xg_per_match = xg_data.get('xg_per_match', 0.0)
        stats.xga_per_match = xg_data.get('xga_per_match', 0.0)
        stats.xg_consistency = xg_data.get('xg_consistency', 0.0)
        stats.xg_recent = xg_data.get('xg_recent', 0.0)
        stats.xga_recent = xg_data.get('xga_recent', 0.0)
        stats.matches_with_xg = xg_data.get('matches_with_xg', 0)
        
        return stats
    
    def _create_ml_features(self, match_data: Dict, league: str) -> MLFeatures:
        """Create ML features from match data"""
        features = MLFeatures()
        
        # Extract features from match data
        home_data = match_data.get('home_team_data', {})
        away_data = match_data.get('away_team_data', {})
        home_xg = match_data.get('home_team_xg', {})
        away_xg = match_data.get('away_team_xg', {})
        
        # Team strength features
        features.home_goals_scored_avg = home_data.get('goals_scored_avg', 0.0)
        features.home_goals_conceded_avg = home_data.get('goals_conceded_avg', 0.0)
        features.away_goals_scored_avg = away_data.get('goals_scored_avg', 0.0)
        features.away_goals_conceded_avg = away_data.get('goals_conceded_avg', 0.0)
        features.home_xg_avg = home_xg.get('xg_per_match', 0.0)
        features.home_xga_avg = home_xg.get('xga_per_match', 0.0)
        features.away_xg_avg = away_xg.get('xg_per_match', 0.0)
        features.away_xga_avg = away_xg.get('xga_per_match', 0.0)
        
        # Form indicators
        features.home_btts_rate_l6 = home_data.get('btts_rate_l6', 0.0)
        features.home_btts_rate_l10 = home_data.get('btts_rate_l10', 0.0)
        features.home_btts_rate_l20 = home_data.get('btts_rate_l20', 0.0)
        features.away_btts_rate_l6 = away_data.get('btts_rate_l6', 0.0)
        features.away_btts_rate_l10 = away_data.get('btts_rate_l10', 0.0)
        features.away_btts_rate_l20 = away_data.get('btts_rate_l20', 0.0)
        
        # League context
        features.league_btts_avg = config.LEAGUE_BTTS_RATES.get(league, 0.55)
        features.league_goals_avg = match_data.get('league_goals_avg', 2.5)
        
        # Match context
        features.match_importance = match_data.get('match_importance', 0.5)
        features.weather_impact = match_data.get('weather_impact', 0.0)
        
        return features
    
    def _calculate_data_quality(self, home_stats, away_stats, home_xg, away_xg) -> float:
        """Calculate overall data quality score"""
        quality_score = 0.0
        max_score = 4.0
        
        # Statistical data quality
        home_matches = home_stats.get('matches_played', 0) if isinstance(home_stats, dict) else getattr(home_stats, 'matches_played', 0)
        away_matches = away_stats.get('matches_played', 0) if isinstance(away_stats, dict) else getattr(away_stats, 'matches_played', 0)
        
        if min(home_matches, away_matches) >= 15:
            quality_score += 1.0
        elif min(home_matches, away_matches) >= 10:
            quality_score += 0.7
        elif min(home_matches, away_matches) >= 5:
            quality_score += 0.4
        
        # xG data quality
        home_xg_matches = home_xg.get('matches_with_xg', 0) if isinstance(home_xg, dict) else getattr(home_xg, 'matches_with_xg', 0)
        away_xg_matches = away_xg.get('matches_with_xg', 0) if isinstance(away_xg, dict) else getattr(away_xg, 'matches_with_xg', 0)
        
        if min(home_xg_matches, away_xg_matches) >= 10:
            quality_score += 1.0
        elif min(home_xg_matches, away_xg_matches) >= 5:
            quality_score += 0.6
        elif min(home_xg_matches, away_xg_matches) >= 3:
            quality_score += 0.3
        
        # Recent data availability
        quality_score += 1.0  # Assume recent data is available
        
        # League data quality
        quality_score += 1.0  # Assume league data is available
        
        return quality_score / max_score
    
    def _load_models(self):
        """Load pre-trained models if available"""
        try:
            # Try to load ML models
            if self.ml_model.load_models():
                logger.info("✅ Pre-trained ML models loaded successfully")
            else:
                logger.info("ℹ️ No pre-trained ML models found - will need training")
                
        except Exception as e:
            logger.warning(f"⚠️ Could not load pre-trained models: {e}")
    
    def update_prediction_result(self, prediction_id: str, actual_result: bool):
        """Update prediction with actual match result for performance tracking"""
        try:
            # Find prediction in history
            for pred in self.prediction_history:
                if f"{pred.home_team}_{pred.away_team}_{pred.match_date}" == prediction_id:
                    # Update performance metrics
                    was_correct = (pred.recommendation == 'YES') == actual_result
                    
                    if was_correct:
                        self.performance_metrics['correct_predictions'] += 1
                    
                    # Update tier-specific accuracy
                    self.performance_metrics['accuracy_by_tier'][pred.confidence_tier].append(was_correct)
                    
                    logger.info(f"📊 Updated prediction result: {prediction_id} - {'Correct' if was_correct else 'Incorrect'}")
                    break
                    
        except Exception as e:
            logger.error(f"❌ Error updating prediction result: {e}")
    
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary"""
        try:
            total = self.performance_metrics['total_predictions']
            correct = self.performance_metrics['correct_predictions']
            
            summary = {
                'total_predictions': total,
                'correct_predictions': correct,
                'overall_accuracy': correct / total if total > 0 else 0.0,
                'tier_accuracy': {}
            }
            
            # Calculate tier-specific accuracy
            for tier, results in self.performance_metrics['accuracy_by_tier'].items():
                if results:
                    tier_accuracy = sum(results) / len(results)
                    summary['tier_accuracy'][tier] = {
                        'accuracy': tier_accuracy,
                        'predictions': len(results)
                    }
            
            return summary
            
        except Exception as e:
            logger.error(f"❌ Error generating performance summary: {e}")
            return {}

# Example usage and testing
if __name__ == "__main__":
    # Initialize the ensemble predictor
    predictor = BTTSEnsemblePredictor()
    
    # Create sample match data
    sample_match_data = {
        'home_team_data': {
            'btts_rate_l6': 0.83,
            'btts_rate_l10': 0.70,
            'btts_rate_l20': 0.65,
            'goals_scored_avg': 1.8,
            'goals_conceded_avg': 1.2,
            'matches_played': 20
        },
        'away_team_data': {
            'btts_rate_l6': 0.67,
            'btts_rate_l10': 0.60,
            'btts_rate_l20': 0.55,
            'goals_scored_avg': 1.5,
            'goals_conceded_avg': 1.4,
            'matches_played': 18
        },
        'home_team_xg': {
            'xg_per_match': 1.6,
            'xga_per_match': 1.1,
            'matches_with_xg': 15
        },
        'away_team_xg': {
            'xg_per_match': 1.3,
            'xga_per_match': 1.3,
            'matches_with_xg': 12
        },
        'league_goals_avg': 2.7,
        'match_importance': 0.6,
        'weather_impact': 0.0
    }
    
    # Generate test prediction
    test_prediction = predictor.predict_match_btts(
        home_team="Test Home Team",
        away_team="Test Away Team", 
        league="Premier League",
        match_date=datetime.now() + timedelta(days=1),
        match_data=sample_match_data
    )
    
    print(f"\n🎯 BTTS Ensemble Prediction Results:")
    print(f"Final Probability: {test_prediction.final_probability:.1%}")
    print(f"Confidence: {test_prediction.final_confidence:.1%}")
    print(f"Recommendation: {test_prediction.recommendation}")
    print(f"Confidence Tier: {test_prediction.confidence_tier}")
    print(f"Key Factors: {', '.join(test_prediction.key_factors)}")
    print(f"Reasoning: {test_prediction.reasoning}")
    print(f"Risk Assessment: {test_prediction.risk_assessment}")
    print(f"Data Quality: {test_prediction.data_quality_score:.1%}")
    
    print("\n✅ BTTS Ensemble Predictor initialized and tested successfully!")
