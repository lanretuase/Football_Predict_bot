"""
BTTS Statistical Foundation Model
Implements the 40% weighted statistical analysis component
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta

from btts_config import config

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class TeamBTTSStats:
    """Container for team BTTS statistics"""
    team_name: str
    
    # Overall BTTS rates
    btts_rate_l6: float = 0.0      # Last 6 matches
    btts_rate_l10: float = 0.0     # Last 10 matches  
    btts_rate_l20: float = 0.0     # Last 20 matches
    
    # Venue-specific BTTS rates
    btts_rate_home: float = 0.0    # Home matches only
    btts_rate_away: float = 0.0    # Away matches only
    
    # Form indicators
    current_btts_streak: int = 0   # Current BTTS streak (+ or -)
    scoring_streak: int = 0        # Consecutive matches scoring
    conceding_streak: int = 0      # Consecutive matches conceding
    
    # Goal statistics
    goals_scored_avg: float = 0.0
    goals_conceded_avg: float = 0.0
    clean_sheet_rate: float = 0.0
    
    # Match counts for validation
    matches_played: int = 0
    home_matches: int = 0
    away_matches: int = 0

class BTTSStatisticalModel:
    """
    Statistical foundation model for BTTS predictions
    Implements the 40% weighted component of the ensemble
    """
    
    def __init__(self):
        self.team_stats_cache: Dict[str, TeamBTTSStats] = {}
        self.league_averages: Dict[str, float] = {}
        self.last_update: Optional[datetime] = None
        
    def calculate_team_btts_stats(self, team_name: str, matches_df: pd.DataFrame, 
                                 is_home: bool = True) -> TeamBTTSStats:
        """
        Calculate comprehensive BTTS statistics for a team
        
        Args:
            team_name: Name of the team
            matches_df: DataFrame with team's recent matches
            is_home: Whether calculating for home or away context
            
        Returns:
            TeamBTTSStats object with calculated statistics
        """
        try:
            if matches_df.empty:
                logger.warning(f"No match data available for {team_name}")
                return TeamBTTSStats(team_name)
            
            # Sort by date (most recent first)
            matches_df = matches_df.sort_values('match_date', ascending=False)
            
            stats = TeamBTTSStats(team_name)
            stats.matches_played = len(matches_df)
            
            # Calculate BTTS rates for different timeframes
            stats.btts_rate_l6 = self._calculate_btts_rate(matches_df.head(6))
            stats.btts_rate_l10 = self._calculate_btts_rate(matches_df.head(10))
            stats.btts_rate_l20 = self._calculate_btts_rate(matches_df.head(20))
            
            # Venue-specific calculations
            home_matches = matches_df[matches_df['venue'] == 'home']
            away_matches = matches_df[matches_df['venue'] == 'away']
            
            stats.home_matches = len(home_matches)
            stats.away_matches = len(away_matches)
            
            if not home_matches.empty:
                stats.btts_rate_home = self._calculate_btts_rate(home_matches.head(10))
            if not away_matches.empty:
                stats.btts_rate_away = self._calculate_btts_rate(away_matches.head(10))
            
            # Goal statistics
            stats.goals_scored_avg = matches_df['goals_for'].mean()
            stats.goals_conceded_avg = matches_df['goals_against'].mean()
            stats.clean_sheet_rate = (matches_df['goals_against'] == 0).mean()
            
            # Streak calculations
            stats.current_btts_streak = self._calculate_btts_streak(matches_df)
            stats.scoring_streak = self._calculate_scoring_streak(matches_df)
            stats.conceding_streak = self._calculate_conceding_streak(matches_df)
            
            # Cache the results
            cache_key = f"{team_name}_{is_home}"
            self.team_stats_cache[cache_key] = stats
            
            logger.info(f"✅ Calculated BTTS stats for {team_name}: "
                       f"L6={stats.btts_rate_l6:.1%}, L10={stats.btts_rate_l10:.1%}, "
                       f"L20={stats.btts_rate_l20:.1%}")
            
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error calculating BTTS stats for {team_name}: {e}")
            return TeamBTTSStats(team_name)
    
    def _calculate_btts_rate(self, matches_df: pd.DataFrame) -> float:
        """Calculate BTTS rate from matches DataFrame"""
        if matches_df.empty:
            return 0.0
        
        # BTTS occurs when both teams score (goals_for > 0 AND goals_against > 0)
        btts_matches = ((matches_df['goals_for'] > 0) & 
                       (matches_df['goals_against'] > 0)).sum()
        
        return btts_matches / len(matches_df)
    
    def _calculate_btts_streak(self, matches_df: pd.DataFrame) -> int:
        """Calculate current BTTS streak (positive for BTTS, negative for no BTTS)"""
        if matches_df.empty:
            return 0
        
        streak = 0
        last_result = None
        
        for _, match in matches_df.iterrows():
            btts = (match['goals_for'] > 0) and (match['goals_against'] > 0)
            
            if last_result is None:
                last_result = btts
                streak = 1 if btts else -1
            elif btts == last_result:
                if btts:
                    streak += 1
                else:
                    streak -= 1
            else:
                break
                
        return streak
    
    def _calculate_scoring_streak(self, matches_df: pd.DataFrame) -> int:
        """Calculate consecutive matches scoring"""
        if matches_df.empty:
            return 0
        
        streak = 0
        for _, match in matches_df.iterrows():
            if match['goals_for'] > 0:
                streak += 1
            else:
                break
        return streak
    
    def _calculate_conceding_streak(self, matches_df: pd.DataFrame) -> int:
        """Calculate consecutive matches conceding"""
        if matches_df.empty:
            return 0
        
        streak = 0
        for _, match in matches_df.iterrows():
            if match['goals_against'] > 0:
                streak += 1
            else:
                break
        return streak
    
    def predict_btts_statistical(self, home_team: str, away_team: str, 
                               home_stats: TeamBTTSStats, away_stats: TeamBTTSStats,
                               league: str = None) -> Dict:
        """
        Generate BTTS prediction using statistical analysis
        
        Args:
            home_team: Home team name
            away_team: Away team name
            home_stats: Home team BTTS statistics
            away_stats: Away team BTTS statistics
            league: League name for adjustments
            
        Returns:
            Dictionary with prediction details
        """
        try:
            # Calculate weighted BTTS averages
            home_weighted_avg = self._calculate_weighted_btts_average(home_stats, True)
            away_weighted_avg = self._calculate_weighted_btts_average(away_stats, False)
            
            # Combined average (core statistical metric)
            combined_average = (home_weighted_avg + away_weighted_avg) / 2
            
            # Form factor adjustments
            form_adjustment = self._calculate_form_adjustment(home_stats, away_stats)
            
            # League-specific adjustments
            league_adjustment = self._get_league_adjustment(league)
            
            # Final statistical probability
            statistical_probability = min(0.95, max(0.05, 
                combined_average + form_adjustment + league_adjustment))
            
            # Confidence calculation
            confidence = self._calculate_statistical_confidence(
                home_stats, away_stats, combined_average, league)
            
            # Generate reasoning
            reasoning = self._generate_statistical_reasoning(
                home_team, away_team, home_stats, away_stats, 
                combined_average, form_adjustment, league_adjustment)
            
            prediction = {
                'model': 'statistical',
                'probability': statistical_probability,
                'confidence': confidence,
                'combined_average': combined_average,
                'home_weighted_avg': home_weighted_avg,
                'away_weighted_avg': away_weighted_avg,
                'form_adjustment': form_adjustment,
                'league_adjustment': league_adjustment,
                'reasoning': reasoning,
                'recommendation': 'YES' if statistical_probability > 0.65 else 'NO'
            }
            
            logger.info(f"📊 Statistical prediction for {home_team} vs {away_team}: "
                       f"{statistical_probability:.1%} (confidence: {confidence:.1%})")
            
            return prediction
            
        except Exception as e:
            logger.error(f"❌ Error in statistical prediction: {e}")
            return {
                'model': 'statistical',
                'probability': 0.5,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _calculate_weighted_btts_average(self, stats: TeamBTTSStats, is_home: bool) -> float:
        """Calculate weighted BTTS average using multiple timeframes"""
        if stats.matches_played < 3:
            return 0.5  # Default for insufficient data
        
        # Weights for different timeframes
        weights = {
            'l6': 0.35,   # Most recent form (35%)
            'l10': 0.30,  # Medium term (30%)
            'l20': 0.35   # Season trend (35%)
        }
        
        # Use venue-specific rate if available
        venue_rate = stats.btts_rate_home if is_home else stats.btts_rate_away
        venue_weight = 0.15 if venue_rate > 0 else 0
        
        # Adjust weights if venue data available
        if venue_weight > 0:
            for key in weights:
                weights[key] *= (1 - venue_weight)
        
        weighted_avg = (
            weights['l6'] * stats.btts_rate_l6 +
            weights['l10'] * stats.btts_rate_l10 +
            weights['l20'] * stats.btts_rate_l20 +
            venue_weight * venue_rate
        )
        
        return weighted_avg
    
    def _calculate_form_adjustment(self, home_stats: TeamBTTSStats, 
                                 away_stats: TeamBTTSStats) -> float:
        """Calculate form-based adjustments to base probability"""
        adjustment = 0.0
        
        # BTTS streak adjustments
        home_streak_adj = min(0.05, max(-0.05, home_stats.current_btts_streak * 0.01))
        away_streak_adj = min(0.05, max(-0.05, away_stats.current_btts_streak * 0.01))
        adjustment += (home_streak_adj + away_streak_adj) / 2
        
        # Scoring/conceding streak bonuses
        if home_stats.scoring_streak >= 3 and away_stats.scoring_streak >= 3:
            adjustment += 0.08  # Both teams in scoring form
        
        if home_stats.conceding_streak >= 3 and away_stats.conceding_streak >= 3:
            adjustment += 0.06  # Both teams conceding regularly
        
        # Clean sheet penalty
        if home_stats.clean_sheet_rate > 0.6 or away_stats.clean_sheet_rate > 0.6:
            adjustment -= 0.05  # Strong defense reduces BTTS chances
        
        return adjustment
    
    def _get_league_adjustment(self, league: str) -> float:
        """Get league-specific adjustment factor"""
        if not league or league not in config.LEAGUE_ADJUSTMENTS:
            return 0.0
        
        adjustments = config.LEAGUE_ADJUSTMENTS[league]
        return adjustments.get('confidence_boost', 0.0) - adjustments.get('confidence_penalty', 0.0)
    
    def _calculate_statistical_confidence(self, home_stats: TeamBTTSStats, 
                                        away_stats: TeamBTTSStats,
                                        combined_average: float, league: str) -> float:
        """Calculate confidence level for statistical prediction"""
        base_confidence = 0.6
        
        # Data quality bonus
        min_matches = min(home_stats.matches_played, away_stats.matches_played)
        if min_matches >= 15:
            base_confidence += 0.15
        elif min_matches >= 10:
            base_confidence += 0.10
        elif min_matches >= 5:
            base_confidence += 0.05
        
        # Consistency bonus (similar BTTS rates across timeframes)
        home_consistency = 1 - abs(home_stats.btts_rate_l6 - home_stats.btts_rate_l20)
        away_consistency = 1 - abs(away_stats.btts_rate_l6 - away_stats.btts_rate_l20)
        consistency_bonus = ((home_consistency + away_consistency) / 2) * 0.1
        base_confidence += consistency_bonus
        
        # Strong signal bonus
        if combined_average >= config.BTTS_STRONG_SIGNAL_THRESHOLD:
            base_confidence += 0.1
        elif combined_average >= 0.6:
            base_confidence += 0.05
        
        # League reliability bonus
        if league in config.LEAGUE_BTTS_RATES:
            base_confidence += 0.05
        
        return min(0.95, base_confidence)
    
    def _generate_statistical_reasoning(self, home_team: str, away_team: str,
                                      home_stats: TeamBTTSStats, away_stats: TeamBTTSStats,
                                      combined_average: float, form_adjustment: float,
                                      league_adjustment: float) -> str:
        """Generate human-readable reasoning for the prediction"""
        reasoning_parts = []
        
        # Combined average analysis
        if combined_average >= 0.75:
            reasoning_parts.append(f"🔥 Very high BTTS probability ({combined_average:.1%}) - both teams consistently involved in BTTS matches")
        elif combined_average >= 0.65:
            reasoning_parts.append(f"✅ Good BTTS probability ({combined_average:.1%}) - favorable historical rates")
        else:
            reasoning_parts.append(f"⚠️ Moderate BTTS probability ({combined_average:.1%}) - mixed historical performance")
        
        # Team-specific insights
        if home_stats.btts_rate_l6 >= 0.8:
            reasoning_parts.append(f"🏠 {home_team} excellent recent BTTS form ({home_stats.btts_rate_l6:.1%} in last 6)")
        if away_stats.btts_rate_l6 >= 0.8:
            reasoning_parts.append(f"✈️ {away_team} excellent recent BTTS form ({away_stats.btts_rate_l6:.1%} in last 6)")
        
        # Form adjustments
        if form_adjustment > 0.05:
            reasoning_parts.append("📈 Positive form trends support BTTS")
        elif form_adjustment < -0.05:
            reasoning_parts.append("📉 Form trends suggest lower BTTS likelihood")
        
        # Defensive concerns
        if home_stats.clean_sheet_rate < 0.3 and away_stats.clean_sheet_rate < 0.3:
            reasoning_parts.append("🛡️ Both teams struggle defensively - supports BTTS")
        
        return " | ".join(reasoning_parts)

    def get_cached_stats(self, team_name: str, is_home: bool = True) -> Optional[TeamBTTSStats]:
        """Retrieve cached team statistics"""
        cache_key = f"{team_name}_{is_home}"
        return self.team_stats_cache.get(cache_key)
    
    def clear_cache(self):
        """Clear the statistics cache"""
        self.team_stats_cache.clear()
        logger.info("🗑️ Statistical model cache cleared")

# Example usage and testing
if __name__ == "__main__":
    # Initialize the statistical model
    model = BTTSStatisticalModel()
    
    # Create sample data for testing
    sample_matches = pd.DataFrame({
        'match_date': pd.date_range('2024-01-01', periods=20, freq='W'),
        'goals_for': [2, 1, 0, 3, 1, 2, 0, 1, 2, 3, 1, 0, 2, 1, 3, 0, 1, 2, 1, 0],
        'goals_against': [1, 2, 1, 2, 0, 1, 0, 2, 1, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 0],
        'venue': ['home', 'away'] * 10
    })
    
    # Test team statistics calculation
    team_stats = model.calculate_team_btts_stats("Test Team", sample_matches)
    print(f"\n📊 Test Team BTTS Statistics:")
    print(f"L6: {team_stats.btts_rate_l6:.1%}")
    print(f"L10: {team_stats.btts_rate_l10:.1%}")
    print(f"L20: {team_stats.btts_rate_l20:.1%}")
    print(f"Goals scored avg: {team_stats.goals_scored_avg:.1f}")
    print(f"Goals conceded avg: {team_stats.goals_conceded_avg:.1f}")
    print(f"BTTS streak: {team_stats.current_btts_streak}")
    
    print("\n✅ BTTS Statistical Model initialized and tested successfully!")
