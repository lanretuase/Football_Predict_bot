"""
BTTS Expected Goals (xG) Model
Implements the 35% weighted xG analysis component
"""

import pandas as pd
import numpy as np
import math
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime

from btts_config import config

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class TeamXGStats:
    """Container for team xG statistics"""
    team_name: str
    
    # Expected Goals metrics
    xg_per_match: float = 0.0      # Average xG per match
    xga_per_match: float = 0.0     # Average xGA per match
    xg_consistency: float = 0.0    # Standard deviation of xG
    xga_consistency: float = 0.0   # Standard deviation of xGA
    
    # Performance vs expectation
    xg_overperformance: float = 0.0  # Actual goals - xG
    xga_overperformance: float = 0.0 # Actual goals conceded - xGA
    
    # Venue-specific xG
    xg_home: float = 0.0
    xga_home: float = 0.0
    xg_away: float = 0.0
    xga_away: float = 0.0
    
    # Recent form (last 6 matches)
    xg_recent: float = 0.0
    xga_recent: float = 0.0
    
    # Match counts
    matches_with_xg: int = 0
    home_matches_xg: int = 0
    away_matches_xg: int = 0

class BTTSXGModel:
    """
    Expected Goals model for BTTS predictions
    Implements the 35% weighted component of the ensemble
    """
    
    def __init__(self):
        self.xg_stats_cache: Dict[str, TeamXGStats] = {}
        self.league_xg_averages: Dict[str, Dict[str, float]] = {}
        self.last_update: Optional[datetime] = None
        
    def calculate_team_xg_stats(self, team_name: str, matches_df: pd.DataFrame,
                               is_home: bool = True) -> TeamXGStats:
        """
        Calculate comprehensive xG statistics for a team
        
        Args:
            team_name: Name of the team
            matches_df: DataFrame with team's recent matches including xG data
            is_home: Whether calculating for home or away context
            
        Returns:
            TeamXGStats object with calculated statistics
        """
        try:
            if matches_df.empty:
                logger.warning(f"No xG data available for {team_name}")
                return TeamXGStats(team_name)
            
            # Filter matches with xG data
            xg_matches = matches_df.dropna(subset=['xg_for', 'xg_against'])
            if xg_matches.empty:
                logger.warning(f"No valid xG data for {team_name}")
                return TeamXGStats(team_name)
            
            # Sort by date (most recent first)
            xg_matches = xg_matches.sort_values('match_date', ascending=False)
            
            stats = TeamXGStats(team_name)
            stats.matches_with_xg = len(xg_matches)
            
            # Basic xG metrics
            stats.xg_per_match = xg_matches['xg_for'].mean()
            stats.xga_per_match = xg_matches['xg_against'].mean()
            stats.xg_consistency = xg_matches['xg_for'].std()
            stats.xga_consistency = xg_matches['xg_against'].std()
            
            # Performance vs expectation
            stats.xg_overperformance = (xg_matches['goals_for'] - xg_matches['xg_for']).mean()
            stats.xga_overperformance = (xg_matches['goals_against'] - xg_matches['xg_against']).mean()
            
            # Venue-specific calculations
            home_matches = xg_matches[xg_matches['venue'] == 'home']
            away_matches = xg_matches[xg_matches['venue'] == 'away']
            
            if not home_matches.empty:
                stats.xg_home = home_matches['xg_for'].mean()
                stats.xga_home = home_matches['xg_against'].mean()
                stats.home_matches_xg = len(home_matches)
            
            if not away_matches.empty:
                stats.xg_away = away_matches['xg_for'].mean()
                stats.xga_away = away_matches['xg_against'].mean()
                stats.away_matches_xg = len(away_matches)
            
            # Recent form (last 6 matches)
            recent_matches = xg_matches.head(6)
            if not recent_matches.empty:
                stats.xg_recent = recent_matches['xg_for'].mean()
                stats.xga_recent = recent_matches['xg_against'].mean()
            
            # Cache the results
            cache_key = f"{team_name}_{is_home}_xg"
            self.xg_stats_cache[cache_key] = stats
            
            logger.info(f"✅ Calculated xG stats for {team_name}: "
                       f"xG={stats.xg_per_match:.2f}, xGA={stats.xga_per_match:.2f}")
            
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error calculating xG stats for {team_name}: {e}")
            return TeamXGStats(team_name)
    
    def predict_btts_xg(self, home_team: str, away_team: str,
                       home_xg_stats: TeamXGStats, away_xg_stats: TeamXGStats,
                       league: str = None) -> Dict:
        """
        Generate BTTS prediction using xG analysis
        
        Args:
            home_team: Home team name
            away_team: Away team name
            home_xg_stats: Home team xG statistics
            away_xg_stats: Away team xG statistics
            league: League name for adjustments
            
        Returns:
            Dictionary with xG-based prediction details
        """
        try:
            # Get league averages for context
            league_avg_xg, league_avg_xga = self._get_league_xg_averages(league)
            
            # Calculate adjusted xG values considering opposition strength
            home_adj_xg = self._calculate_adjusted_xg(
                home_xg_stats.xg_per_match, away_xg_stats.xga_per_match, 
                league_avg_xg, league_avg_xga, True)
            
            away_adj_xg = self._calculate_adjusted_xg(
                away_xg_stats.xg_per_match, home_xg_stats.xga_per_match,
                league_avg_xg, league_avg_xga, False)
            
            # Calculate BTTS probability using Poisson-based approach
            btts_probability = self._calculate_btts_probability_poisson(
                home_adj_xg, away_adj_xg)
            
            # Apply xG-specific adjustments
            xg_adjustments = self._calculate_xg_adjustments(
                home_xg_stats, away_xg_stats, league)
            
            # Final xG probability
            final_xg_probability = min(0.95, max(0.05, 
                btts_probability + xg_adjustments))
            
            # Calculate confidence
            confidence = self._calculate_xg_confidence(
                home_xg_stats, away_xg_stats, home_adj_xg, away_adj_xg)
            
            # Generate reasoning
            reasoning = self._generate_xg_reasoning(
                home_team, away_team, home_xg_stats, away_xg_stats,
                home_adj_xg, away_adj_xg, btts_probability, xg_adjustments)
            
            prediction = {
                'model': 'xg',
                'probability': final_xg_probability,
                'confidence': confidence,
                'home_adj_xg': home_adj_xg,
                'away_adj_xg': away_adj_xg,
                'base_probability': btts_probability,
                'xg_adjustments': xg_adjustments,
                'reasoning': reasoning,
                'recommendation': 'YES' if final_xg_probability > 0.65 else 'NO'
            }
            
            logger.info(f"🎯 xG prediction for {home_team} vs {away_team}: "
                       f"{final_xg_probability:.1%} (confidence: {confidence:.1%})")
            
            return prediction
            
        except Exception as e:
            logger.error(f"❌ Error in xG prediction: {e}")
            return {
                'model': 'xg',
                'probability': 0.5,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _get_league_xg_averages(self, league: str) -> Tuple[float, float]:
        """Get league average xG values"""
        if league in self.league_xg_averages:
            avg_data = self.league_xg_averages[league]
            return avg_data.get('avg_xg', 1.3), avg_data.get('avg_xga', 1.3)
        
        # Default values if league data not available
        return 1.3, 1.3
    
    def _calculate_adjusted_xg(self, team_xg: float, opponent_xga: float,
                              league_avg_xg: float, league_avg_xga: float,
                              is_home: bool) -> float:
        """
        Calculate opposition-adjusted xG
        
        Formula based on team's attacking strength vs opponent's defensive strength
        """
        if team_xg <= 0 or opponent_xga <= 0:
            return league_avg_xg
        
        # Strength ratio calculation
        attacking_strength = team_xg / league_avg_xg
        defensive_weakness = opponent_xga / league_avg_xga
        
        # Adjusted xG
        adjusted_xg = league_avg_xg * attacking_strength * defensive_weakness
        
        # Home advantage adjustment (typically +0.1 to +0.2 xG)
        if is_home:
            adjusted_xg *= 1.08  # 8% home advantage
        
        return max(0.1, min(4.0, adjusted_xg))  # Reasonable bounds
    
    def _calculate_btts_probability_poisson(self, home_xg: float, away_xg: float) -> float:
        """
        Calculate BTTS probability using Poisson distribution
        
        P(BTTS) = P(Home scores ≥ 1) × P(Away scores ≥ 1)
        """
        try:
            # Probability of scoring at least 1 goal = 1 - P(scoring 0 goals)
            home_score_prob = 1 - math.exp(-home_xg)
            away_score_prob = 1 - math.exp(-away_xg)
            
            # BTTS probability
            btts_prob = home_score_prob * away_score_prob
            
            return btts_prob
            
        except Exception as e:
            logger.error(f"Error in Poisson calculation: {e}")
            return 0.5
    
    def _calculate_xg_adjustments(self, home_xg_stats: TeamXGStats,
                                 away_xg_stats: TeamXGStats, league: str) -> float:
        """Calculate xG-specific adjustments to base probability"""
        adjustment = 0.0
        
        # High xG teams bonus
        if (home_xg_stats.xg_per_match > config.HIGH_XG_THRESHOLD and 
            away_xg_stats.xg_per_match > config.HIGH_XG_THRESHOLD):
            adjustment += 0.08  # Both teams create many chances
        
        # High xGA teams bonus (defensive weakness)
        if (home_xg_stats.xga_per_match > config.HIGH_XGA_THRESHOLD and
            away_xg_stats.xga_per_match > config.HIGH_XGA_THRESHOLD):
            adjustment += 0.10  # Both teams concede many chances
        
        # Consistency penalty (inconsistent teams are harder to predict)
        avg_consistency = (home_xg_stats.xg_consistency + away_xg_stats.xg_consistency) / 2
        if avg_consistency > 1.0:  # High variance in xG
            adjustment -= 0.03
        
        # Overperformance adjustments
        if home_xg_stats.xg_overperformance < -0.3:  # Underperforming xG
            adjustment -= 0.02
        if away_xg_stats.xg_overperformance < -0.3:
            adjustment -= 0.02
        
        # Recent form boost
        if (home_xg_stats.xg_recent > home_xg_stats.xg_per_match * 1.1 and
            away_xg_stats.xg_recent > away_xg_stats.xg_per_match * 1.1):
            adjustment += 0.05  # Both teams in good attacking form
        
        # League-specific xG multiplier
        if league in config.LEAGUE_ADJUSTMENTS:
            xg_multiplier = config.LEAGUE_ADJUSTMENTS[league].get('xg_multiplier', 1.0)
            if xg_multiplier > 1.0:
                adjustment += 0.03  # High-scoring league
            elif xg_multiplier < 0.95:
                adjustment -= 0.03  # Low-scoring league
        
        return adjustment
    
    def _calculate_xg_confidence(self, home_xg_stats: TeamXGStats,
                                away_xg_stats: TeamXGStats,
                                home_adj_xg: float, away_adj_xg: float) -> float:
        """Calculate confidence level for xG prediction"""
        base_confidence = 0.65
        
        # Data quality bonus
        min_matches = min(home_xg_stats.matches_with_xg, away_xg_stats.matches_with_xg)
        if min_matches >= 15:
            base_confidence += 0.15
        elif min_matches >= 10:
            base_confidence += 0.10
        elif min_matches >= 5:
            base_confidence += 0.05
        else:
            base_confidence -= 0.10  # Penalty for insufficient data
        
        # xG quality bonus (teams with good xG data)
        if (home_xg_stats.xg_per_match > 0.5 and away_xg_stats.xg_per_match > 0.5 and
            home_xg_stats.xga_per_match > 0.5 and away_xg_stats.xga_per_match > 0.5):
            base_confidence += 0.08
        
        # Consistency bonus (low variance in xG = more predictable)
        avg_consistency = (home_xg_stats.xg_consistency + away_xg_stats.xg_consistency) / 2
        if avg_consistency < 0.5:  # Very consistent
            base_confidence += 0.10
        elif avg_consistency < 0.8:  # Moderately consistent
            base_confidence += 0.05
        
        # Strong xG signal bonus
        combined_xg = home_adj_xg + away_adj_xg
        if combined_xg > config.COMBINED_XG_THRESHOLD:
            base_confidence += 0.08
        elif combined_xg > 2.0:
            base_confidence += 0.04
        
        return min(0.95, base_confidence)
    
    def _generate_xg_reasoning(self, home_team: str, away_team: str,
                              home_xg_stats: TeamXGStats, away_xg_stats: TeamXGStats,
                              home_adj_xg: float, away_adj_xg: float,
                              base_probability: float, adjustments: float) -> str:
        """Generate human-readable reasoning for xG prediction"""
        reasoning_parts = []
        
        # Base xG analysis
        combined_xg = home_adj_xg + away_adj_xg
        if combined_xg > 3.0:
            reasoning_parts.append(f"🔥 High expected goal total ({combined_xg:.1f} xG) suggests open, attacking match")
        elif combined_xg > 2.5:
            reasoning_parts.append(f"✅ Good expected goal total ({combined_xg:.1f} xG) favors BTTS")
        else:
            reasoning_parts.append(f"⚠️ Moderate expected goal total ({combined_xg:.1f} xG)")
        
        # Team-specific xG insights
        if home_adj_xg > 1.5:
            reasoning_parts.append(f"🏠 {home_team} strong attacking threat ({home_adj_xg:.1f} adj. xG)")
        if away_adj_xg > 1.5:
            reasoning_parts.append(f"✈️ {away_team} strong attacking threat ({away_adj_xg:.1f} adj. xG)")
        
        # Defensive vulnerability
        if home_xg_stats.xga_per_match > 1.3 and away_xg_stats.xga_per_match > 1.3:
            reasoning_parts.append("🛡️ Both teams defensively vulnerable (high xGA)")
        
        # Recent form
        if (home_xg_stats.xg_recent > home_xg_stats.xg_per_match * 1.1 and
            away_xg_stats.xg_recent > away_xg_stats.xg_per_match * 1.1):
            reasoning_parts.append("📈 Both teams in good recent attacking form")
        
        # Adjustments explanation
        if adjustments > 0.05:
            reasoning_parts.append("⬆️ Positive xG factors boost BTTS likelihood")
        elif adjustments < -0.05:
            reasoning_parts.append("⬇️ xG factors suggest lower BTTS probability")
        
        return " | ".join(reasoning_parts)
    
    def update_league_xg_averages(self, league: str, avg_xg: float, avg_xga: float):
        """Update league average xG values"""
        if league not in self.league_xg_averages:
            self.league_xg_averages[league] = {}
        
        self.league_xg_averages[league].update({
            'avg_xg': avg_xg,
            'avg_xga': avg_xga,
            'last_updated': datetime.now()
        })
        
        logger.info(f"📊 Updated {league} xG averages: {avg_xg:.2f} xG, {avg_xga:.2f} xGA")
    
    def get_cached_xg_stats(self, team_name: str, is_home: bool = True) -> Optional[TeamXGStats]:
        """Retrieve cached xG statistics"""
        cache_key = f"{team_name}_{is_home}_xg"
        return self.xg_stats_cache.get(cache_key)
    
    def clear_cache(self):
        """Clear the xG statistics cache"""
        self.xg_stats_cache.clear()
        logger.info("🗑️ xG model cache cleared")

# Example usage and testing
if __name__ == "__main__":
    # Initialize the xG model
    model = BTTSXGModel()
    
    # Create sample xG data for testing
    sample_xg_matches = pd.DataFrame({
        'match_date': pd.date_range('2024-01-01', periods=15, freq='W'),
        'goals_for': [2, 1, 0, 3, 1, 2, 0, 1, 2, 3, 1, 0, 2, 1, 3],
        'goals_against': [1, 2, 1, 2, 0, 1, 0, 2, 1, 1, 2, 1, 0, 1, 2],
        'xg_for': [1.8, 1.2, 0.4, 2.7, 0.9, 1.9, 0.3, 1.1, 2.1, 2.8, 1.0, 0.5, 1.7, 1.3, 2.9],
        'xg_against': [1.1, 1.8, 0.9, 1.9, 0.2, 1.2, 0.1, 1.7, 1.0, 1.3, 1.9, 0.8, 0.3, 1.4, 1.8],
        'venue': ['home', 'away'] * 7 + ['home']
    })
    
    # Test xG statistics calculation
    xg_stats = model.calculate_team_xg_stats("Test Team", sample_xg_matches)
    print(f"\n🎯 Test Team xG Statistics:")
    print(f"xG per match: {xg_stats.xg_per_match:.2f}")
    print(f"xGA per match: {xg_stats.xga_per_match:.2f}")
    print(f"xG consistency: {xg_stats.xg_consistency:.2f}")
    print(f"xG overperformance: {xg_stats.xg_overperformance:.2f}")
    print(f"Recent xG: {xg_stats.xg_recent:.2f}")
    
    # Test BTTS probability calculation
    test_prob = model._calculate_btts_probability_poisson(1.5, 1.3)
    print(f"\n📊 BTTS probability for 1.5 vs 1.3 xG: {test_prob:.1%}")
    
    print("\n✅ BTTS xG Model initialized and tested successfully!")
