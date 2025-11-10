"""
BTTS Feature Engineering Pipeline
Advanced feature creation and preprocessing for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

from btts_config import config

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class AdvancedFeatures:
    """Container for advanced engineered features"""
    # Momentum features
    home_momentum_score: float = 0.0
    away_momentum_score: float = 0.0
    combined_momentum: float = 0.0
    
    # Strength differential features
    attack_strength_diff: float = 0.0
    defense_strength_diff: float = 0.0
    overall_strength_diff: float = 0.0
    
    # Form trend features
    home_form_gradient: float = 0.0
    away_form_gradient: float = 0.0
    home_btts_trend: float = 0.0
    away_btts_trend: float = 0.0
    
    # Situational features
    rivalry_factor: float = 0.0
    pressure_index: float = 0.0
    fatigue_factor: float = 0.0
    
    # Advanced statistical features
    poisson_btts_prob: float = 0.0
    binomial_btts_prob: float = 0.0
    entropy_score: float = 0.0

class BTTSFeatureEngineer:
    """
    Advanced feature engineering for BTTS predictions
    Creates sophisticated features from raw team data
    """
    
    def __init__(self):
        self.scalers = {}
        self.feature_stats = {}
        self.league_benchmarks = {}
        
    def engineer_comprehensive_features(self, home_data: Dict, away_data: Dict,
                                      match_context: Dict, league: str) -> Dict:
        """
        Create comprehensive feature set for BTTS prediction
        
        Args:
            home_data: Home team statistics and history
            away_data: Away team statistics and history
            match_context: Match-specific context (date, importance, etc.)
            league: League name for context
            
        Returns:
            Dictionary with engineered features
        """
        try:
            logger.info("🔧 Engineering comprehensive features...")
            
            features = {}
            
            # Basic statistical features
            basic_features = self._create_basic_features(home_data, away_data)
            features.update(basic_features)
            
            # Advanced momentum features
            momentum_features = self._create_momentum_features(home_data, away_data)
            features.update(momentum_features)
            
            # Strength differential features
            strength_features = self._create_strength_features(home_data, away_data, league)
            features.update(strength_features)
            
            # Form trend features
            trend_features = self._create_trend_features(home_data, away_data)
            features.update(trend_features)
            
            # Situational features
            situational_features = self._create_situational_features(
                home_data, away_data, match_context, league)
            features.update(situational_features)
            
            # Advanced statistical features
            statistical_features = self._create_statistical_features(home_data, away_data)
            features.update(statistical_features)
            
            # Interaction features
            interaction_features = self._create_interaction_features(features)
            features.update(interaction_features)
            
            # League-specific adjustments
            league_features = self._create_league_features(features, league)
            features.update(league_features)
            
            logger.info(f"✅ Created {len(features)} engineered features")
            return features
            
        except Exception as e:
            logger.error(f"❌ Error in feature engineering: {e}")
            return {}
    
    def _create_basic_features(self, home_data: Dict, away_data: Dict) -> Dict:
        """Create basic statistical features"""
        features = {}
        
        # Goal-based features
        features['home_goals_scored_avg'] = home_data.get('goals_scored_avg', 0.0)
        features['home_goals_conceded_avg'] = home_data.get('goals_conceded_avg', 0.0)
        features['away_goals_scored_avg'] = away_data.get('goals_scored_avg', 0.0)
        features['away_goals_conceded_avg'] = away_data.get('goals_conceded_avg', 0.0)
        
        # BTTS rate features
        features['home_btts_rate_l6'] = home_data.get('btts_rate_l6', 0.0)
        features['home_btts_rate_l10'] = home_data.get('btts_rate_l10', 0.0)
        features['home_btts_rate_l20'] = home_data.get('btts_rate_l20', 0.0)
        features['away_btts_rate_l6'] = away_data.get('btts_rate_l6', 0.0)
        features['away_btts_rate_l10'] = away_data.get('btts_rate_l10', 0.0)
        features['away_btts_rate_l20'] = away_data.get('btts_rate_l20', 0.0)
        
        # Venue-specific features
        features['home_goals_scored_home'] = home_data.get('goals_scored_home_avg', 0.0)
        features['home_goals_conceded_home'] = home_data.get('goals_conceded_home_avg', 0.0)
        features['away_goals_scored_away'] = away_data.get('goals_scored_away_avg', 0.0)
        features['away_goals_conceded_away'] = away_data.get('goals_conceded_away_avg', 0.0)
        
        # Clean sheet features
        features['home_clean_sheet_rate'] = home_data.get('clean_sheet_rate', 0.0)
        features['away_clean_sheet_rate'] = away_data.get('clean_sheet_rate', 0.0)
        
        return features
    
    def _create_momentum_features(self, home_data: Dict, away_data: Dict) -> Dict:
        """Create momentum-based features"""
        features = {}
        
        # Recent form momentum (weighted by recency)
        home_recent_results = home_data.get('recent_results', [])
        away_recent_results = away_data.get('recent_results', [])
        
        features['home_momentum_score'] = self._calculate_momentum_score(home_recent_results)
        features['away_momentum_score'] = self._calculate_momentum_score(away_recent_results)
        features['combined_momentum'] = (features['home_momentum_score'] + 
                                       features['away_momentum_score']) / 2
        
        # BTTS momentum
        home_btts_recent = home_data.get('recent_btts', [])
        away_btts_recent = away_data.get('recent_btts', [])
        
        features['home_btts_momentum'] = self._calculate_btts_momentum(home_btts_recent)
        features['away_btts_momentum'] = self._calculate_btts_momentum(away_btts_recent)
        
        # Scoring streak features
        features['home_scoring_streak'] = home_data.get('scoring_streak', 0)
        features['away_scoring_streak'] = away_data.get('scoring_streak', 0)
        features['home_conceding_streak'] = home_data.get('conceding_streak', 0)
        features['away_conceding_streak'] = away_data.get('conceding_streak', 0)
        
        return features
    
    def _create_strength_features(self, home_data: Dict, away_data: Dict, league: str) -> Dict:
        """Create team strength differential features"""
        features = {}
        
        # Get league averages for normalization
        league_avg_goals = config.LEAGUE_BTTS_RATES.get(league, 0.55) * 2.5  # Approximate
        
        # Attacking strength (relative to league average)
        home_attack_strength = home_data.get('goals_scored_avg', 0.0) / league_avg_goals
        away_attack_strength = away_data.get('goals_scored_avg', 0.0) / league_avg_goals
        
        # Defensive strength (inverse of goals conceded)
        home_defense_strength = league_avg_goals / max(0.1, home_data.get('goals_conceded_avg', 1.0))
        away_defense_strength = league_avg_goals / max(0.1, away_data.get('goals_conceded_avg', 1.0))
        
        # Strength differentials
        features['attack_strength_diff'] = home_attack_strength - away_attack_strength
        features['defense_strength_diff'] = home_defense_strength - away_defense_strength
        features['overall_strength_diff'] = (home_attack_strength + home_defense_strength) - \
                                          (away_attack_strength + away_defense_strength)
        
        # Combined attacking threat
        features['combined_attack_strength'] = home_attack_strength + away_attack_strength
        features['combined_defense_weakness'] = (2.0 - home_defense_strength - away_defense_strength)
        
        # Matchup-specific features
        features['home_attack_vs_away_defense'] = home_attack_strength / away_defense_strength
        features['away_attack_vs_home_defense'] = away_attack_strength / home_defense_strength
        
        return features
    
    def _create_trend_features(self, home_data: Dict, away_data: Dict) -> Dict:
        """Create form trend features"""
        features = {}
        
        # Goal scoring trends
        home_goals_trend = self._calculate_trend(home_data.get('recent_goals_scored', []))
        away_goals_trend = self._calculate_trend(away_data.get('recent_goals_scored', []))
        
        features['home_goals_trend'] = home_goals_trend
        features['away_goals_trend'] = away_goals_trend
        
        # Goal conceding trends
        home_conceded_trend = self._calculate_trend(home_data.get('recent_goals_conceded', []))
        away_conceded_trend = self._calculate_trend(away_data.get('recent_goals_conceded', []))
        
        features['home_conceded_trend'] = home_conceded_trend
        features['away_conceded_trend'] = away_conceded_trend
        
        # BTTS trends
        home_btts_values = [1 if x else 0 for x in home_data.get('recent_btts', [])]
        away_btts_values = [1 if x else 0 for x in away_data.get('recent_btts', [])]
        
        features['home_btts_trend'] = self._calculate_trend(home_btts_values)
        features['away_btts_trend'] = self._calculate_trend(away_btts_values)
        
        # Form gradient (improvement/decline)
        features['home_form_gradient'] = self._calculate_form_gradient(
            home_data.get('recent_results', []))
        features['away_form_gradient'] = self._calculate_form_gradient(
            away_data.get('recent_results', []))
        
        return features
    
    def _create_situational_features(self, home_data: Dict, away_data: Dict,
                                   match_context: Dict, league: str) -> Dict:
        """Create situational and contextual features"""
        features = {}
        
        # Match importance
        features['match_importance'] = match_context.get('match_importance', 0.5)
        
        # Weather impact
        features['weather_impact'] = match_context.get('weather_impact', 0.0)
        
        # Day of week effect
        match_date = match_context.get('match_date', datetime.now())
        features['is_weekend'] = 1.0 if match_date.weekday() >= 5 else 0.0
        
        # Season phase
        features['season_phase'] = self._calculate_season_phase(match_date)
        
        # Rivalry factor (based on historical meetings)
        features['rivalry_factor'] = match_context.get('rivalry_factor', 0.0)
        
        # Pressure index (based on league position, recent form)
        features['pressure_index'] = self._calculate_pressure_index(home_data, away_data)
        
        # Fatigue factor (based on recent match frequency)
        features['fatigue_factor'] = self._calculate_fatigue_factor(
            home_data.get('recent_match_dates', []),
            away_data.get('recent_match_dates', [])
        )
        
        # League competitiveness
        features['league_competitiveness'] = config.LEAGUE_BTTS_RATES.get(league, 0.55)
        
        return features
    
    def _create_statistical_features(self, home_data: Dict, away_data: Dict) -> Dict:
        """Create advanced statistical features"""
        features = {}
        
        # Poisson-based BTTS probability
        home_goals_avg = home_data.get('goals_scored_avg', 0.0)
        away_goals_avg = away_data.get('goals_scored_avg', 0.0)
        home_conceded_avg = home_data.get('goals_conceded_avg', 0.0)
        away_conceded_avg = away_data.get('goals_conceded_avg', 0.0)
        
        # Adjusted goal expectations
        home_expected_goals = (home_goals_avg + away_conceded_avg) / 2
        away_expected_goals = (away_goals_avg + home_conceded_avg) / 2
        
        # Poisson probabilities
        home_score_prob = 1 - np.exp(-home_expected_goals) if home_expected_goals > 0 else 0
        away_score_prob = 1 - np.exp(-away_expected_goals) if away_expected_goals > 0 else 0
        
        features['poisson_btts_prob'] = home_score_prob * away_score_prob
        features['poisson_total_goals'] = home_expected_goals + away_expected_goals
        
        # Variance and consistency features
        features['home_goal_variance'] = home_data.get('goals_variance', 0.0)
        features['away_goal_variance'] = away_data.get('goals_variance', 0.0)
        features['combined_variance'] = features['home_goal_variance'] + features['away_goal_variance']
        
        # Entropy (unpredictability) score
        home_btts_rate = home_data.get('btts_rate_l10', 0.5)
        away_btts_rate = away_data.get('btts_rate_l10', 0.5)
        
        features['entropy_score'] = self._calculate_entropy(home_btts_rate, away_btts_rate)
        
        return features
    
    def _create_interaction_features(self, features: Dict) -> Dict:
        """Create interaction features between existing features"""
        interaction_features = {}
        
        # Attack vs Defense interactions
        if 'home_goals_scored_avg' in features and 'away_goals_conceded_avg' in features:
            interaction_features['home_attack_away_defense'] = \
                features['home_goals_scored_avg'] * (2.0 - features['away_goals_conceded_avg'])
        
        if 'away_goals_scored_avg' in features and 'home_goals_conceded_avg' in features:
            interaction_features['away_attack_home_defense'] = \
                features['away_goals_scored_avg'] * (2.0 - features['home_goals_conceded_avg'])
        
        # BTTS rate interactions
        if 'home_btts_rate_l6' in features and 'away_btts_rate_l6' in features:
            interaction_features['btts_rate_product'] = \
                features['home_btts_rate_l6'] * features['away_btts_rate_l6']
            interaction_features['btts_rate_sum'] = \
                features['home_btts_rate_l6'] + features['away_btts_rate_l6']
        
        # Momentum interactions
        if 'home_momentum_score' in features and 'away_momentum_score' in features:
            interaction_features['momentum_differential'] = \
                features['home_momentum_score'] - features['away_momentum_score']
            interaction_features['momentum_product'] = \
                features['home_momentum_score'] * features['away_momentum_score']
        
        return interaction_features
    
    def _create_league_features(self, features: Dict, league: str) -> Dict:
        """Create league-specific adjusted features"""
        league_features = {}
        
        # League BTTS rate
        league_btts_rate = config.LEAGUE_BTTS_RATES.get(league, 0.55)
        league_features['league_btts_avg'] = league_btts_rate
        
        # League adjustments
        if league in config.LEAGUE_ADJUSTMENTS:
            adjustments = config.LEAGUE_ADJUSTMENTS[league]
            
            # Apply league-specific multipliers
            xg_multiplier = adjustments.get('xg_multiplier', 1.0)
            if 'poisson_btts_prob' in features:
                league_features['league_adjusted_btts_prob'] = \
                    features['poisson_btts_prob'] * xg_multiplier
        
        # League competitiveness index
        league_features['league_competitiveness'] = self._get_league_competitiveness(league)
        
        return league_features
    
    def _calculate_momentum_score(self, recent_results: List[str]) -> float:
        """Calculate momentum score from recent results"""
        if not recent_results:
            return 0.0
        
        weights = [0.4, 0.3, 0.2, 0.1]  # Recent matches weighted more heavily
        score = 0.0
        
        for i, result in enumerate(recent_results[:4]):
            weight = weights[i] if i < len(weights) else 0.05
            if result == 'W':
                score += weight * 1.0
            elif result == 'D':
                score += weight * 0.5
            # Loss = 0 points
        
        return score
    
    def _calculate_btts_momentum(self, recent_btts: List[bool]) -> float:
        """Calculate BTTS momentum from recent matches"""
        if not recent_btts:
            return 0.0
        
        weights = [0.4, 0.3, 0.2, 0.1]
        score = 0.0
        
        for i, btts in enumerate(recent_btts[:4]):
            weight = weights[i] if i < len(weights) else 0.05
            if btts:
                score += weight
        
        return score
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend (slope) from a series of values"""
        if len(values) < 2:
            return 0.0
        
        x = np.arange(len(values))
        y = np.array(values)
        
        # Simple linear regression slope
        n = len(values)
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
                (n * np.sum(x**2) - np.sum(x)**2)
        
        return slope
    
    def _calculate_form_gradient(self, recent_results: List[str]) -> float:
        """Calculate form gradient (improvement/decline)"""
        if len(recent_results) < 3:
            return 0.0
        
        # Convert results to points
        points = []
        for result in recent_results:
            if result == 'W':
                points.append(3)
            elif result == 'D':
                points.append(1)
            else:
                points.append(0)
        
        return self._calculate_trend(points)
    
    def _calculate_season_phase(self, match_date: datetime) -> float:
        """Calculate season phase (0 = start, 1 = end)"""
        # Assume season runs from August to May
        year = match_date.year
        if match_date.month >= 8:
            season_start = datetime(year, 8, 1)
            season_end = datetime(year + 1, 5, 31)
        else:
            season_start = datetime(year - 1, 8, 1)
            season_end = datetime(year, 5, 31)
        
        total_days = (season_end - season_start).days
        days_elapsed = (match_date - season_start).days
        
        return min(1.0, max(0.0, days_elapsed / total_days))
    
    def _calculate_pressure_index(self, home_data: Dict, away_data: Dict) -> float:
        """Calculate pressure index based on team situations"""
        pressure = 0.0
        
        # League position pressure (if available)
        home_position = home_data.get('league_position', 10)
        away_position = away_data.get('league_position', 10)
        
        # Top 4 or relegation battle = higher pressure
        if home_position <= 4 or home_position >= 17:
            pressure += 0.3
        if away_position <= 4 or away_position >= 17:
            pressure += 0.3
        
        # Recent form pressure
        home_recent_points = home_data.get('recent_points', 6)
        away_recent_points = away_data.get('recent_points', 6)
        
        if home_recent_points < 4:  # Poor recent form
            pressure += 0.2
        if away_recent_points < 4:
            pressure += 0.2
        
        return min(1.0, pressure)
    
    def _calculate_fatigue_factor(self, home_dates: List[datetime], 
                                away_dates: List[datetime]) -> float:
        """Calculate fatigue factor based on recent match frequency"""
        if not home_dates or not away_dates:
            return 0.0
        
        # Calculate average days between matches
        home_gaps = []
        for i in range(1, len(home_dates)):
            gap = (home_dates[i-1] - home_dates[i]).days
            home_gaps.append(gap)
        
        away_gaps = []
        for i in range(1, len(away_dates)):
            gap = (away_dates[i-1] - away_dates[i]).days
            away_gaps.append(gap)
        
        home_avg_gap = np.mean(home_gaps) if home_gaps else 7
        away_avg_gap = np.mean(away_gaps) if away_gaps else 7
        
        # Fatigue increases as gap decreases below 4 days
        home_fatigue = max(0, (4 - home_avg_gap) / 4) if home_avg_gap < 4 else 0
        away_fatigue = max(0, (4 - away_avg_gap) / 4) if away_avg_gap < 4 else 0
        
        return (home_fatigue + away_fatigue) / 2
    
    def _calculate_entropy(self, home_btts_rate: float, away_btts_rate: float) -> float:
        """Calculate entropy (unpredictability) score"""
        # Entropy is highest when probabilities are around 0.5
        home_entropy = -home_btts_rate * np.log2(home_btts_rate + 1e-10) - \
                      (1 - home_btts_rate) * np.log2(1 - home_btts_rate + 1e-10)
        
        away_entropy = -away_btts_rate * np.log2(away_btts_rate + 1e-10) - \
                      (1 - away_btts_rate) * np.log2(1 - away_btts_rate + 1e-10)
        
        return (home_entropy + away_entropy) / 2
    
    def _get_league_competitiveness(self, league: str) -> float:
        """Get league competitiveness score"""
        competitiveness_scores = {
            'Premier League': 0.95,
            'La Liga': 0.90,
            'Bundesliga': 0.88,
            'Serie A': 0.85,
            'Ligue 1': 0.80,
            'Eredivisie': 0.75,
            'Championship': 0.85
        }
        
        return competitiveness_scores.get(league, 0.70)
    
    def normalize_features(self, features: Dict, fit: bool = False) -> Dict:
        """Normalize features using stored scalers"""
        try:
            normalized_features = {}
            
            for feature_name, value in features.items():
                if isinstance(value, (int, float)):
                    if fit:
                        # Fit new scaler
                        scaler = MinMaxScaler()
                        normalized_value = scaler.fit_transform([[value]])[0][0]
                        self.scalers[feature_name] = scaler
                    else:
                        # Use existing scaler
                        if feature_name in self.scalers:
                            normalized_value = self.scalers[feature_name].transform([[value]])[0][0]
                        else:
                            normalized_value = value  # No scaling if scaler not found
                    
                    normalized_features[feature_name] = normalized_value
                else:
                    normalized_features[feature_name] = value
            
            return normalized_features
            
        except Exception as e:
            logger.error(f"❌ Error normalizing features: {e}")
            return features

# Example usage and testing
if __name__ == "__main__":
    # Initialize feature engineer
    engineer = BTTSFeatureEngineer()
    
    # Sample team data
    home_data = {
        'goals_scored_avg': 1.8,
        'goals_conceded_avg': 1.2,
        'btts_rate_l6': 0.83,
        'btts_rate_l10': 0.70,
        'btts_rate_l20': 0.65,
        'clean_sheet_rate': 0.3,
        'recent_results': ['W', 'W', 'D', 'L', 'W'],
        'recent_btts': [True, True, False, True, True],
        'recent_goals_scored': [2, 3, 1, 0, 2],
        'recent_goals_conceded': [1, 1, 1, 2, 0],
        'scoring_streak': 4,
        'conceding_streak': 0
    }
    
    away_data = {
        'goals_scored_avg': 1.5,
        'goals_conceded_avg': 1.4,
        'btts_rate_l6': 0.67,
        'btts_rate_l10': 0.60,
        'btts_rate_l20': 0.55,
        'clean_sheet_rate': 0.25,
        'recent_results': ['L', 'W', 'D', 'W', 'L'],
        'recent_btts': [True, False, True, True, False],
        'recent_goals_scored': [1, 2, 1, 3, 0],
        'recent_goals_conceded': [2, 1, 1, 2, 1],
        'scoring_streak': 0,
        'conceding_streak': 5
    }
    
    match_context = {
        'match_date': datetime.now() + timedelta(days=1),
        'match_importance': 0.7,
        'weather_impact': 0.0,
        'rivalry_factor': 0.3
    }
    
    # Engineer features
    features = engineer.engineer_comprehensive_features(
        home_data, away_data, match_context, 'Premier League'
    )
    
    print(f"\n🔧 Engineered Features Summary:")
    print(f"Total features created: {len(features)}")
    
    # Show some key features
    key_features = [
        'home_goals_scored_avg', 'away_goals_scored_avg',
        'combined_attack_strength', 'poisson_btts_prob',
        'home_momentum_score', 'away_momentum_score',
        'entropy_score', 'league_competitiveness'
    ]
    
    print(f"\n🔑 Key Features:")
    for feature in key_features:
        if feature in features:
            print(f"   {feature}: {features[feature]:.3f}")
    
    print("\n✅ BTTS Feature Engineer tested successfully!")
