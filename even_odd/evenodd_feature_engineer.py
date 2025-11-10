"""
Feature Engineering for Even/Odd Goals Prediction
Analyzes patterns to predict if goals will be Even (0,2,4,6...) or Odd (1,3,5,7...)
Predicts: Team A, Team B, and Total Match Goals
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

from evenodd_config import config

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EvenOddFeatureEngineer:
    """Extract features for even/odd goals prediction"""
    
    def __init__(self):
        self.config = config
    
    def _is_even(self, goals: int) -> bool:
        """Check if goals are even"""
        return goals % 2 == 0
    
    def _calculate_even_probability(self, even_count: int, total_count: int) -> float:
        """Calculate probability of even goals"""
        if total_count == 0:
            return 0.5  # Default 50-50 if no data
        return even_count / total_count
    
    def analyze_h2h_team_pattern(self, h2h_matches: List[Dict], team_id: int, 
                                  is_home: bool = True) -> Dict[str, float]:
        """
        Analyze H2H even/odd pattern for a specific team
        
        Args:
            h2h_matches: List of H2H match dictionaries
            team_id: Which team to analyze (1 = Team A, 2 = Team B)
            is_home: Is the team playing at home in the upcoming match
            
        Returns:
            Dictionary with even/odd probabilities and pattern strength
        """
        if not h2h_matches or len(h2h_matches) < self.config.MIN_H2H_MATCHES:
            return {
                'even_probability': 0.5,
                'odd_probability': 0.5,
                'pattern_strength': 0.0,
                'avg_goals': 0.0,
                'consecutive_count': 0
            }
        
        goals_list = []
        even_count = 0
        consecutive_even = 0
        consecutive_odd = 0
        max_consecutive_even = 0
        max_consecutive_odd = 0
        last_was_even = None
        
        # Apply exponential decay - recent matches matter more
        weights = [self.config.RECENT_FORM_WEIGHT_DECAY ** i for i in range(len(h2h_matches))]
        weights_sum = sum(weights)
        weights = [w / weights_sum for w in weights]  # Normalize
        
        for i, match in enumerate(h2h_matches):
            score = match.get('score', {}).get('fulltime', {})
            home_goals = score.get('home', 0)
            away_goals = score.get('away', 0)
            
            # Determine which team's goals to analyze
            goals = home_goals if team_id == 1 else away_goals
            goals_list.append(goals)
            
            is_even = self._is_even(goals)
            
            # Weighted count
            if is_even:
                even_count += weights[i]
                if last_was_even is True:
                    consecutive_even += 1
                    max_consecutive_even = max(max_consecutive_even, consecutive_even)
                else:
                    consecutive_even = 1
                consecutive_odd = 0
            else:
                if last_was_even is False:
                    consecutive_odd += 1
                    max_consecutive_odd = max(max_consecutive_odd, consecutive_odd)
                else:
                    consecutive_odd = 1
                consecutive_even = 0
            
            last_was_even = is_even
        
        # Calculate probabilities
        even_prob = even_count  # Already weighted
        odd_prob = 1.0 - even_prob
        
        # Pattern strength (how consistent is the pattern)
        if len(goals_list) >= 3:
            # Check consistency
            even_goals = [g for g in goals_list if self._is_even(g)]
            consistency = max(len(even_goals), len(goals_list) - len(even_goals)) / len(goals_list)
            pattern_strength = consistency
        else:
            pattern_strength = 0.5
        
        # Boost for consecutive patterns
        if max_consecutive_even >= 3:
            even_prob *= self.config.CONSECUTIVE_EVEN_WEIGHT
        elif max_consecutive_odd >= 3:
            odd_prob *= self.config.CONSECUTIVE_ODD_WEIGHT
        
        # Normalize after boost
        total = even_prob + odd_prob
        even_prob /= total
        odd_prob /= total
        
        return {
            'even_probability': even_prob,
            'odd_probability': odd_prob,
            'pattern_strength': pattern_strength,
            'avg_goals': np.mean(goals_list) if goals_list else 0.0,
            'consecutive_count': max(max_consecutive_even, max_consecutive_odd),
            'last_5_goals': goals_list[:5] if len(goals_list) >= 5 else goals_list
        }
    
    def analyze_h2h_total_pattern(self, h2h_matches: List[Dict]) -> Dict[str, float]:
        """
        Analyze H2H even/odd pattern for total match goals
        
        Args:
            h2h_matches: List of H2H match dictionaries
            
        Returns:
            Dictionary with even/odd probabilities for total goals
        """
        if not h2h_matches or len(h2h_matches) < self.config.MIN_H2H_MATCHES:
            return {
                'even_probability': 0.5,
                'odd_probability': 0.5,
                'pattern_strength': 0.0,
                'avg_total_goals': 0.0
            }
        
        total_goals_list = []
        even_count = 0
        
        # Apply exponential decay
        weights = [self.config.RECENT_FORM_WEIGHT_DECAY ** i for i in range(len(h2h_matches))]
        weights_sum = sum(weights)
        weights = [w / weights_sum for w in weights]
        
        for i, match in enumerate(h2h_matches):
            score = match.get('score', {}).get('fulltime', {})
            home_goals = score.get('home', 0)
            away_goals = score.get('away', 0)
            total_goals = home_goals + away_goals
            
            total_goals_list.append(total_goals)
            
            if self._is_even(total_goals):
                even_count += weights[i]
        
        even_prob = even_count
        odd_prob = 1.0 - even_prob
        
        # Pattern strength
        if len(total_goals_list) >= 3:
            even_matches = [g for g in total_goals_list if self._is_even(g)]
            consistency = max(len(even_matches), len(total_goals_list) - len(even_matches)) / len(total_goals_list)
            pattern_strength = consistency
        else:
            pattern_strength = 0.5
        
        return {
            'even_probability': even_prob,
            'odd_probability': odd_prob,
            'pattern_strength': pattern_strength,
            'avg_total_goals': np.mean(total_goals_list) if total_goals_list else 0.0,
            'last_5_totals': total_goals_list[:5] if len(total_goals_list) >= 5 else total_goals_list
        }
    
    def analyze_team_recent_form(self, team_matches: List[Dict], 
                                   team_id: int) -> Dict[str, float]:
        """
        Analyze team's recent even/odd pattern
        
        Args:
            team_matches: List of team's recent matches
            team_id: Team identifier
            
        Returns:
            Dictionary with even/odd pattern analysis
        """
        if not team_matches or len(team_matches) < self.config.MIN_RECENT_MATCHES:
            return {
                'even_probability': 0.5,
                'odd_probability': 0.5,
                'pattern_strength': 0.0,
                'avg_goals_scored': 0.0,
                'recent_pattern': 'unknown'
            }
        
        goals_scored = []
        goals_conceded = []
        even_scored_count = 0
        
        # Apply exponential decay
        weights = [self.config.RECENT_FORM_WEIGHT_DECAY ** i for i in range(len(team_matches))]
        weights_sum = sum(weights)
        weights = [w / weights_sum for w in weights]
        
        for i, match in enumerate(team_matches):
            score = match.get('score', {}).get('fulltime', {})
            is_home = match.get('teams', {}).get('home', {}).get('id') == team_id
            
            scored = score.get('home', 0) if is_home else score.get('away', 0)
            conceded = score.get('away', 0) if is_home else score.get('home', 0)
            
            goals_scored.append(scored)
            goals_conceded.append(conceded)
            
            if self._is_even(scored):
                even_scored_count += weights[i]
        
        even_prob = even_scored_count
        odd_prob = 1.0 - even_prob
        
        # Identify recent pattern
        if len(goals_scored) >= 3:
            last_3_even = sum(1 for g in goals_scored[:3] if self._is_even(g))
            if last_3_even == 3:
                recent_pattern = 'strong_even'
            elif last_3_even == 0:
                recent_pattern = 'strong_odd'
            elif last_3_even == 2:
                recent_pattern = 'lean_even'
            elif last_3_even == 1:
                recent_pattern = 'lean_odd'
            else:
                recent_pattern = 'balanced'
        else:
            recent_pattern = 'insufficient_data'
        
        # Pattern strength
        if len(goals_scored) >= 5:
            even_matches = [g for g in goals_scored if self._is_even(g)]
            consistency = max(len(even_matches), len(goals_scored) - len(even_matches)) / len(goals_scored)
            pattern_strength = consistency
        else:
            pattern_strength = 0.5
        
        return {
            'even_probability': even_prob,
            'odd_probability': odd_prob,
            'pattern_strength': pattern_strength,
            'avg_goals_scored': np.mean(goals_scored) if goals_scored else 0.0,
            'avg_goals_conceded': np.mean(goals_conceded) if goals_conceded else 0.0,
            'recent_pattern': recent_pattern,
            'last_5_scored': goals_scored[:5] if len(goals_scored) >= 5 else goals_scored
        }
    
    def analyze_opponent_defense(self, opponent_matches: List[Dict],
                                  opponent_id: int) -> Dict[str, float]:
        """
        Analyze opponent's defensive even/odd pattern (goals conceded)
        
        Args:
            opponent_matches: List of opponent's recent matches
            opponent_id: Opponent team identifier
            
        Returns:
            Dictionary with defensive pattern analysis
        """
        if not opponent_matches or len(opponent_matches) < self.config.MIN_RECENT_MATCHES:
            return {
                'even_conceded_probability': 0.5,
                'odd_conceded_probability': 0.5,
                'avg_goals_conceded': 0.0,
                'defensive_pattern': 'unknown'
            }
        
        goals_conceded = []
        even_conceded_count = 0
        
        # Apply exponential decay
        weights = [self.config.RECENT_FORM_WEIGHT_DECAY ** i for i in range(len(opponent_matches))]
        weights_sum = sum(weights)
        weights = [w / weights_sum for w in weights]
        
        for i, match in enumerate(opponent_matches):
            score = match.get('score', {}).get('fulltime', {})
            is_home = match.get('teams', {}).get('home', {}).get('id') == opponent_id
            
            conceded = score.get('away', 0) if is_home else score.get('home', 0)
            goals_conceded.append(conceded)
            
            if self._is_even(conceded):
                even_conceded_count += weights[i]
        
        even_prob = even_conceded_count
        odd_prob = 1.0 - even_prob
        
        # Defensive pattern
        avg_conceded = np.mean(goals_conceded) if goals_conceded else 0.0
        if avg_conceded < 1.0:
            defensive_pattern = 'tight'
        elif avg_conceded > 2.0:
            defensive_pattern = 'leaky'
        else:
            defensive_pattern = 'average'
        
        return {
            'even_conceded_probability': even_prob,
            'odd_conceded_probability': odd_prob,
            'avg_goals_conceded': avg_conceded,
            'defensive_pattern': defensive_pattern,
            'last_5_conceded': goals_conceded[:5] if len(goals_conceded) >= 5 else goals_conceded
        }
    
    def calculate_match_context_adjustment(self, context: Dict) -> Dict[str, float]:
        """
        Calculate adjustments based on match context
        
        Args:
            context: Dictionary with context flags
            
        Returns:
            Adjustment factors for even/odd predictions
        """
        adjustment = {
            'goal_expectation_modifier': 1.0,
            'variance_modifier': 1.0,
            'even_boost': 0.0,
            'odd_boost': 0.0
        }
        
        # Derby matches tend to be tighter - fewer goals
        if context.get('is_derby', False):
            adjustment['goal_expectation_modifier'] *= (1 - self.config.DERBY_IMPACT)
            adjustment['even_boost'] += 0.02  # Slight boost to even (0-0, 2-2 more likely)
        
        # Fatigue reduces goals
        if context.get('team_a_fatigue', False) or context.get('team_b_fatigue', False):
            adjustment['goal_expectation_modifier'] *= (1 - self.config.FATIGUE_IMPACT)
        
        # Must-win situations increase goals
        if context.get('must_win', False):
            adjustment['goal_expectation_modifier'] *= (1 + self.config.MUST_WIN_BOOST)
            adjustment['odd_boost'] += 0.03  # Slight boost to odd goals
        
        # Bad weather reduces goals
        if context.get('bad_weather', False):
            adjustment['goal_expectation_modifier'] *= (1 - self.config.WEATHER_IMPACT)
            adjustment['even_boost'] += 0.02
        
        # High-stakes matches can be tight
        if context.get('high_stakes', False):
            adjustment['variance_modifier'] *= 0.95
            adjustment['even_boost'] += 0.02
        
        return adjustment
    
    def predict_team_goals(self, team_name: str, opponent_name: str,
                           h2h_matches: List[Dict], team_matches: List[Dict],
                           opponent_matches: List[Dict], is_home: bool,
                           team_id: int, opponent_id: int,
                           match_context: Dict) -> Dict:
        """
        Predict even/odd for a specific team's goals
        
        Args:
            team_name: Name of the team
            opponent_name: Name of the opponent
            h2h_matches: H2H history
            team_matches: Team's recent matches
            opponent_matches: Opponent's recent matches
            is_home: Is team playing at home
            team_id: Team identifier
            opponent_id: Opponent identifier
            match_context: Match context factors
            
        Returns:
            Complete prediction for team goals
        """
        logger.info(f"Predicting even/odd for {team_name}")
        
        # Analyze all factors
        h2h_team = self.analyze_h2h_team_pattern(h2h_matches, team_id, is_home)
        team_form = self.analyze_team_recent_form(team_matches, team_id)
        opponent_def = self.analyze_opponent_defense(opponent_matches, opponent_id)
        context_adj = self.calculate_match_context_adjustment(match_context)
        
        # Home/away adjustment
        home_away_factor = self.config.HOME_GOAL_BOOST if is_home else self.config.AWAY_GOAL_PENALTY
        
        # Weighted combination using TEAM_WEIGHTS
        weights = self.config.TEAM_WEIGHTS
        
        even_prob = (
            weights['h2h_team_pattern'] * h2h_team['even_probability'] +
            weights['team_recent_form'] * team_form['even_probability'] +
            weights['opponent_defense'] * opponent_def['even_conceded_probability'] +
            weights['home_away_factor'] * (0.52 if is_home else 0.48) +  # Slight home bias
            weights['match_context'] * 0.5  # Neutral base
        )
        
        # Apply context adjustments
        even_prob += context_adj['even_boost']
        
        # Ensure probabilities are valid
        even_prob = max(0.0, min(1.0, even_prob))
        odd_prob = 1.0 - even_prob
        
        # Determine prediction
        if even_prob >= self.config.EVEN_STRONG_THRESHOLD:
            prediction = 'Even'
            confidence_score = even_prob
        elif odd_prob >= self.config.ODD_STRONG_THRESHOLD:
            prediction = 'Odd'
            confidence_score = odd_prob
        else:
            # Close call - go with higher probability
            if even_prob > odd_prob:
                prediction = 'Even (Lean)'
                confidence_score = even_prob
            else:
                prediction = 'Odd (Lean)'
                confidence_score = odd_prob
        
        # Confidence level
        if confidence_score >= self.config.CONFIDENCE_HIGH_THRESHOLD:
            confidence_level = 'High'
        elif confidence_score >= self.config.CONFIDENCE_MEDIUM_THRESHOLD:
            confidence_level = 'Medium'
        else:
            confidence_level = 'Low'
        
        return {
            'team': team_name,
            'opponent': opponent_name,
            'is_home': is_home,
            'prediction': prediction,
            'even_probability': even_prob,
            'odd_probability': odd_prob,
            'confidence_score': confidence_score,
            'confidence_level': confidence_level,
            'h2h_analysis': h2h_team,
            'team_form_analysis': team_form,
            'opponent_defense_analysis': opponent_def,
            'context_adjustment': context_adj
        }
    
    def predict_total_match_goals(self, match_name: str, h2h_matches: List[Dict],
                                   team_a_matches: List[Dict], team_b_matches: List[Dict],
                                   team_a_id: int, team_b_id: int,
                                   match_context: Dict) -> Dict:
        """
        Predict even/odd for total match goals
        
        Args:
            match_name: Match description
            h2h_matches: H2H history
            team_a_matches: Team A recent matches
            team_b_matches: Team B recent matches
            team_a_id: Team A identifier
            team_b_id: Team B identifier
            match_context: Match context factors
            
        Returns:
            Complete prediction for total match goals
        """
        logger.info(f"Predicting total even/odd for {match_name}")
        
        # Analyze all factors
        h2h_total = self.analyze_h2h_total_pattern(h2h_matches)
        team_a_form = self.analyze_team_recent_form(team_a_matches, team_a_id)
        team_b_form = self.analyze_team_recent_form(team_b_matches, team_b_id)
        context_adj = self.calculate_match_context_adjustment(match_context)
        
        # Combined offensive tendency (avg of both teams' scoring patterns)
        combined_offense_even = (team_a_form['even_probability'] + team_b_form['even_probability']) / 2
        
        # Combined defensive tendency (avg of both teams' conceding patterns)
        team_a_conceding_even = self._is_even(int(team_a_form.get('avg_goals_conceded', 0)))
        team_b_conceding_even = self._is_even(int(team_b_form.get('avg_goals_conceded', 0)))
        combined_defense_even = 0.5  # Simplified
        
        # League average (assume balanced for now)
        league_even_prob = 0.5
        
        # Weighted combination using MATCH_WEIGHTS
        weights = self.config.MATCH_WEIGHTS
        
        even_prob = (
            weights['h2h_total_pattern'] * h2h_total['even_probability'] +
            weights['combined_offense'] * combined_offense_even +
            weights['combined_defense'] * combined_defense_even +
            weights['league_avg'] * league_even_prob +
            weights['match_context'] * 0.5
        )
        
        # Apply context adjustments
        even_prob += context_adj['even_boost']
        even_prob -= context_adj['odd_boost']
        
        # Adjust based on expected total goals
        avg_goals = h2h_total.get('avg_total_goals', 2.5)
        if avg_goals < self.config.LOW_SCORING_THRESHOLD:
            even_prob += 0.03  # Low scoring favors even (0-0, 0-2, 2-0)
        elif avg_goals > self.config.HIGH_SCORING_THRESHOLD:
            odd_prob_boost = 0.02  # High scoring slightly favors odd
            even_prob -= odd_prob_boost
        
        # Ensure probabilities are valid
        even_prob = max(0.0, min(1.0, even_prob))
        odd_prob = 1.0 - even_prob
        
        # Determine prediction
        if even_prob >= self.config.EVEN_STRONG_THRESHOLD:
            prediction = 'Even'
            confidence_score = even_prob
        elif odd_prob >= self.config.ODD_STRONG_THRESHOLD:
            prediction = 'Odd'
            confidence_score = odd_prob
        else:
            if even_prob > odd_prob:
                prediction = 'Even (Lean)'
                confidence_score = even_prob
            else:
                prediction = 'Odd (Lean)'
                confidence_score = odd_prob
        
        # Confidence level
        if confidence_score >= self.config.CONFIDENCE_HIGH_THRESHOLD:
            confidence_level = 'High'
        elif confidence_score >= self.config.CONFIDENCE_MEDIUM_THRESHOLD:
            confidence_level = 'Medium'
        else:
            confidence_level = 'Low'
        
        return {
            'match': match_name,
            'prediction': prediction,
            'even_probability': even_prob,
            'odd_probability': odd_prob,
            'confidence_score': confidence_score,
            'confidence_level': confidence_level,
            'h2h_total_analysis': h2h_total,
            'combined_offense': {'even_prob': combined_offense_even},
            'expected_goals': avg_goals,
            'context_adjustment': context_adj
        }
    
    def extract_all_features(self, team_a: str, team_b: str,
                            h2h_matches: List[Dict],
                            team_a_matches: List[Dict],
                            team_b_matches: List[Dict],
                            match_context: Dict) -> Dict:
        """
        Extract all features and make complete predictions
        
        Args:
            team_a: Team A name
            team_b: Team B name
            h2h_matches: H2H match history
            team_a_matches: Team A recent matches
            team_b_matches: Team B recent matches
            match_context: Match context factors
            
        Returns:
            Complete prediction package for all three markets
        """
        logger.info(f"Extracting features for {team_a} vs {team_b}")
        
        # Team IDs
        team_a_id = 1
        team_b_id = 2
        
        # Predict Team A goals (home)
        team_a_prediction = self.predict_team_goals(
            team_a, team_b, h2h_matches, team_a_matches, team_b_matches,
            is_home=True, team_id=team_a_id, opponent_id=team_b_id,
            match_context=match_context
        )
        
        # Predict Team B goals (away)
        team_b_prediction = self.predict_team_goals(
            team_b, team_a, h2h_matches, team_b_matches, team_a_matches,
            is_home=False, team_id=team_b_id, opponent_id=team_a_id,
            match_context=match_context
        )
        
        # Predict total match goals
        match_prediction = self.predict_total_match_goals(
            f"{team_a} vs {team_b}", h2h_matches,
            team_a_matches, team_b_matches,
            team_a_id, team_b_id, match_context
        )
        
        return {
            'match': f"{team_a} vs {team_b}",
            'team_a': team_a,
            'team_b': team_b,
            'team_a_prediction': team_a_prediction,
            'team_b_prediction': team_b_prediction,
            'total_match_prediction': match_prediction,
            'timestamp': datetime.now().isoformat()
        }
