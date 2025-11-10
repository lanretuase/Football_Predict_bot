"""
Double Chance Analyzer
Analyzes matches for 1X and X2 predictions
"""

import logging
from typing import Dict, List, Tuple
from doublechance_config import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DoubleChanceAnalyzer:
    """Analyzes matches for Double Chance predictions (1X and X2)"""
    
    def __init__(self):
        self.config = config
    
    def analyze(self, home_team: str, away_team: str, 
                h2h_matches: List[Dict], home_matches: List[Dict], 
                away_matches: List[Dict], match_context: Dict = None) -> Dict:
        """
        Analyze match for Double Chance predictions
        
        Args:
            home_team: Home team name
            away_team: Away team name
            h2h_matches: Head-to-head match data [{'home_score': int, 'away_score': int}, ...]
            home_matches: Recent home team matches [{'scored': int, 'conceded': int, 'was_home': bool, 'result': str}, ...]
            away_matches: Recent away team matches [{'scored': int, 'conceded': int, 'was_home': bool, 'result': str}, ...]
            match_context: Optional context {'derby': bool, 'high_stakes': bool, 'home_favorite': bool, etc.}
        
        Returns:
            Complete analysis with 1X and X2 predictions
        """
        logger.info(f"Analyzing Double Chance for {home_team} vs {away_team}")
        
        if match_context is None:
            match_context = {}
        
        # Calculate 1X factors
        home_win_rate = self._calculate_win_rate(home_matches, as_home=True)
        home_draw_rate = self._calculate_draw_rate(home_matches)
        away_loss_rate = self._calculate_loss_rate(away_matches, as_away=True)
        home_unbeaten_rate = self._calculate_unbeaten_rate(home_matches)
        h2h_1x_rate = self._calculate_h2h_1x_rate(h2h_matches, home_team)
        
        # Calculate X2 factors
        away_win_rate = self._calculate_win_rate(away_matches, as_home=False)
        away_draw_rate = self._calculate_draw_rate(away_matches)
        home_loss_rate = self._calculate_loss_rate(home_matches, as_away=False)
        away_unbeaten_rate = self._calculate_unbeaten_rate(away_matches)
        h2h_x2_rate = self._calculate_h2h_x2_rate(h2h_matches, away_team)
        
        # Combined draw tendency
        draw_rate_combined = (home_draw_rate + away_draw_rate) / 2
        
        # Calculate 1X probability
        prob_1x = (
            (home_win_rate * self.config.WEIGHTS_1X['home_win_rate']) +
            (draw_rate_combined * self.config.WEIGHTS_1X['draw_rate_combined']) +
            (away_loss_rate * self.config.WEIGHTS_1X['away_loss_rate']) +
            (h2h_1x_rate * self.config.WEIGHTS_1X['h2h_1x_rate']) +
            (home_unbeaten_rate * self.config.WEIGHTS_1X['home_unbeaten_rate'])
        )
        
        # Calculate X2 probability
        prob_x2 = (
            (away_win_rate * self.config.WEIGHTS_X2['away_win_rate']) +
            (draw_rate_combined * self.config.WEIGHTS_X2['draw_rate_combined']) +
            (home_loss_rate * self.config.WEIGHTS_X2['home_loss_rate']) +
            (h2h_x2_rate * self.config.WEIGHTS_X2['h2h_x2_rate']) +
            (away_unbeaten_rate * self.config.WEIGHTS_X2['away_unbeaten_rate'])
        )
        
        # Apply context adjustments
        prob_1x, prob_x2 = self._apply_context(prob_1x, prob_x2, match_context, 
                                               home_matches, away_matches)
        
        # Determine predictions
        prediction_1x, confidence_1x = self._determine_1x_prediction(prob_1x)
        prediction_x2, confidence_x2 = self._determine_x2_prediction(prob_x2)
        
        # Determine best bet
        best_bet = self._determine_best_bet(prob_1x, prob_x2, confidence_1x, confidence_x2)
        
        # Recent form analysis
        home_form = self._analyze_form(home_matches[:self.config.RECENT_FORM_MATCHES])
        away_form = self._analyze_form(away_matches[:self.config.RECENT_FORM_MATCHES])
        
        return {
            'match': f"{home_team} vs {away_team}",
            'home_team': home_team,
            'away_team': away_team,
            
            # 1X Analysis
            'prediction_1x': {
                'prediction': prediction_1x,
                'probability': prob_1x,
                'confidence_level': confidence_1x,
                'factors': {
                    'home_win_rate': home_win_rate,
                    'draw_rate_combined': draw_rate_combined,
                    'away_loss_rate': away_loss_rate,
                    'h2h_1x_rate': h2h_1x_rate,
                    'home_unbeaten_rate': home_unbeaten_rate
                }
            },
            
            # X2 Analysis
            'prediction_x2': {
                'prediction': prediction_x2,
                'probability': prob_x2,
                'confidence_level': confidence_x2,
                'factors': {
                    'away_win_rate': away_win_rate,
                    'draw_rate_combined': draw_rate_combined,
                    'home_loss_rate': home_loss_rate,
                    'h2h_x2_rate': h2h_x2_rate,
                    'away_unbeaten_rate': away_unbeaten_rate
                }
            },
            
            # Best Recommendation
            'best_bet': best_bet,
            
            # Enhanced Team Analysis
            'home_analysis': {
                'form': home_form,
                'momentum': self._calculate_momentum(home_matches),
                'win_rate': home_win_rate,
                'draw_rate': home_draw_rate,
                'loss_rate': home_loss_rate,
                'unbeaten_rate': home_unbeaten_rate,
                'recent_results': self._get_recent_results(home_matches[:5]),
                'avg_goals_scored': self._calculate_recent_goals_scored(home_matches),
                'avg_goals_conceded': self._calculate_recent_goals_conceded(home_matches),
                'clean_sheet_rate': self._calculate_clean_sheet_rate(home_matches),
                'scoring_rate': self._calculate_scoring_rate(home_matches)
            },
            
            'away_analysis': {
                'form': away_form,
                'momentum': self._calculate_momentum(away_matches),
                'win_rate': away_win_rate,
                'draw_rate': away_draw_rate,
                'loss_rate': away_loss_rate,
                'unbeaten_rate': away_unbeaten_rate,
                'recent_results': self._get_recent_results(away_matches[:5]),
                'avg_goals_scored': self._calculate_recent_goals_scored(away_matches),
                'avg_goals_conceded': self._calculate_recent_goals_conceded(away_matches),
                'clean_sheet_rate': self._calculate_clean_sheet_rate(away_matches),
                'scoring_rate': self._calculate_scoring_rate(away_matches)
            },
            
            # H2H Analysis
            'h2h_analysis': {
                '1x_rate': h2h_1x_rate,
                'x2_rate': h2h_x2_rate,
                'draw_rate': self._calculate_h2h_draw_rate(h2h_matches),
                'total_matches': len(h2h_matches)
            }
        }
    
    def _calculate_win_rate(self, matches: List[Dict], as_home: bool = True) -> float:
        """Calculate win rate"""
        if not matches:
            return 0.0
        wins = sum(1 for m in matches if m.get('result') == 'W')
        return wins / len(matches)
    
    def _calculate_draw_rate(self, matches: List[Dict]) -> float:
        """Calculate draw rate"""
        if not matches:
            return 0.0
        draws = sum(1 for m in matches if m.get('result') == 'D')
        return draws / len(matches)
    
    def _calculate_loss_rate(self, matches: List[Dict], as_away: bool = True) -> float:
        """Calculate loss rate"""
        if not matches:
            return 0.0
        losses = sum(1 for m in matches if m.get('result') == 'L')
        return losses / len(matches)
    
    def _calculate_unbeaten_rate(self, matches: List[Dict]) -> float:
        """Calculate unbeaten rate (wins + draws)"""
        if not matches:
            return 0.0
        unbeaten = sum(1 for m in matches if m.get('result') in ['W', 'D'])
        return unbeaten / len(matches)
    
    def _calculate_h2h_1x_rate(self, h2h_matches: List[Dict], home_team: str) -> float:
        """Calculate 1X rate in H2H (home wins or draws)"""
        if not h2h_matches:
            return 0.5  # Default neutral
        
        count_1x = 0
        for match in h2h_matches:
            home_score = match.get('home_score', 0)
            away_score = match.get('away_score', 0)
            if home_score >= away_score:  # Home win or draw
                count_1x += 1
        
        return count_1x / len(h2h_matches)
    
    def _calculate_h2h_x2_rate(self, h2h_matches: List[Dict], away_team: str) -> float:
        """Calculate X2 rate in H2H (away wins or draws)"""
        if not h2h_matches:
            return 0.5  # Default neutral
        
        count_x2 = 0
        for match in h2h_matches:
            home_score = match.get('home_score', 0)
            away_score = match.get('away_score', 0)
            if away_score >= home_score:  # Away win or draw
                count_x2 += 1
        
        return count_x2 / len(h2h_matches)
    
    def _calculate_h2h_draw_rate(self, h2h_matches: List[Dict]) -> float:
        """Calculate draw rate in H2H"""
        if not h2h_matches:
            return 0.0
        
        draws = sum(1 for m in h2h_matches if m.get('home_score') == m.get('away_score'))
        return draws / len(h2h_matches)
    
    def _apply_context(self, prob_1x: float, prob_x2: float, context: Dict,
                      home_matches: List[Dict], away_matches: List[Dict]) -> Tuple[float, float]:
        """Apply match context adjustments"""
        
        # Derby match - favors home team
        if context.get('derby', False):
            prob_1x += self.config.DERBY_HOME_BOOST
            logger.info(f"Derby match: +{self.config.DERBY_HOME_BOOST} to 1X")
        
        # High stakes - increases draw probability for both
        if context.get('high_stakes', False):
            prob_1x += self.config.HIGH_STAKES_DRAW_BOOST
            prob_x2 += self.config.HIGH_STAKES_DRAW_BOOST
            logger.info(f"High stakes: +{self.config.HIGH_STAKES_DRAW_BOOST} to both")
        
        # Home team is favorite
        if context.get('home_favorite', False):
            prob_1x += self.config.FAVORITE_1X_BOOST
            logger.info(f"Home favorite: +{self.config.FAVORITE_1X_BOOST} to 1X")
        
        # Away team is underdog
        if context.get('away_underdog', False):
            prob_x2 += self.config.UNDERDOG_X2_BOOST
            logger.info(f"Away underdog: +{self.config.UNDERDOG_X2_BOOST} to X2")
        
        # Bad weather - increases draw probability
        if context.get('bad_weather', False):
            prob_1x += self.config.BAD_WEATHER_DRAW_BOOST
            prob_x2 += self.config.BAD_WEATHER_DRAW_BOOST
            logger.info(f"Bad weather: +{self.config.BAD_WEATHER_DRAW_BOOST} to both")
        
        # Key injuries
        if context.get('home_injuries', False):
            prob_1x += self.config.INJURY_PENALTY
            logger.info(f"Home injuries: {self.config.INJURY_PENALTY} to 1X")
        
        if context.get('away_injuries', False):
            prob_x2 += self.config.INJURY_PENALTY
            logger.info(f"Away injuries: {self.config.INJURY_PENALTY} to X2")
        
        # Ensure probabilities stay within bounds
        prob_1x = max(0.0, min(1.0, prob_1x))
        prob_x2 = max(0.0, min(1.0, prob_x2))
        
        return prob_1x, prob_x2
    
    def _determine_1x_prediction(self, probability: float) -> Tuple[str, str]:
        """Determine 1X prediction and confidence"""
        if probability >= self.config.STRONG_1X_THRESHOLD:
            prediction = "STRONG 1X"
        elif probability >= self.config.MODERATE_1X_THRESHOLD:
            prediction = "MODERATE 1X"
        else:
            prediction = "WEAK 1X"
        
        # Confidence level
        if probability >= self.config.CONFIDENCE_HIGH_THRESHOLD:
            confidence = "High"
        elif probability >= self.config.CONFIDENCE_MEDIUM_THRESHOLD:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        return prediction, confidence
    
    def _determine_x2_prediction(self, probability: float) -> Tuple[str, str]:
        """Determine X2 prediction and confidence"""
        if probability >= self.config.STRONG_X2_THRESHOLD:
            prediction = "STRONG X2"
        elif probability >= self.config.MODERATE_X2_THRESHOLD:
            prediction = "MODERATE X2"
        else:
            prediction = "WEAK X2"
        
        # Confidence level
        if probability >= self.config.CONFIDENCE_HIGH_THRESHOLD:
            confidence = "High"
        elif probability >= self.config.CONFIDENCE_MEDIUM_THRESHOLD:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        return prediction, confidence
    
    def _determine_best_bet(self, prob_1x: float, prob_x2: float, 
                           conf_1x: str, conf_x2: str) -> Dict:
        """Determine which double chance bet is best"""
        
        # If both are weak, recommend caution
        if prob_1x < self.config.MODERATE_1X_THRESHOLD and prob_x2 < self.config.MODERATE_X2_THRESHOLD:
            return {
                'recommendation': "AVOID",
                'reason': "Both 1X and X2 show low probability",
                'confidence': "Low"
            }
        
        # Compare probabilities
        if prob_1x > prob_x2:
            diff = prob_1x - prob_x2
            if diff >= 0.15:  # Significant difference
                return {
                    'recommendation': "1X",
                    'reason': f"1X significantly stronger ({prob_1x:.1%} vs {prob_x2:.1%})",
                    'confidence': conf_1x,
                    'probability': prob_1x
                }
            else:
                return {
                    'recommendation': "1X",
                    'reason': f"1X slightly better ({prob_1x:.1%} vs {prob_x2:.1%})",
                    'confidence': conf_1x,
                    'probability': prob_1x
                }
        else:
            diff = prob_x2 - prob_1x
            if diff >= 0.15:  # Significant difference
                return {
                    'recommendation': "X2",
                    'reason': f"X2 significantly stronger ({prob_x2:.1%} vs {prob_1x:.1%})",
                    'confidence': conf_x2,
                    'probability': prob_x2
                }
            else:
                return {
                    'recommendation': "X2",
                    'reason': f"X2 slightly better ({prob_x2:.1%} vs {prob_1x:.1%})",
                    'confidence': conf_x2,
                    'probability': prob_x2
                }
    
    def _analyze_form(self, recent_matches: List[Dict]) -> str:
        """Analyze recent form"""
        if not recent_matches:
            return "Unknown"
        
        wins = sum(1 for m in recent_matches if m.get('result') == 'W')
        draws = sum(1 for m in recent_matches if m.get('result') == 'D')
        losses = sum(1 for m in recent_matches if m.get('result') == 'L')
        
        if wins >= self.config.GOOD_FORM_THRESHOLD:
            return "Excellent"
        elif wins + draws >= 4:
            return "Good"
        elif losses >= self.config.BAD_FORM_THRESHOLD:
            return "Poor"
        else:
            return "Average"
    
    def _get_recent_results(self, matches: List[Dict]) -> List[str]:
        """Get recent results string"""
        return [m.get('result', 'U') for m in matches[:5]]
    
    def _calculate_recent_goals_scored(self, matches: List[Dict]) -> float:
        """Calculate average goals scored in recent matches"""
        if not matches:
            return 0.0
        total_goals = sum(m.get('scored', 0) for m in matches[:5])
        return total_goals / min(len(matches), 5)
    
    def _calculate_recent_goals_conceded(self, matches: List[Dict]) -> float:
        """Calculate average goals conceded in recent matches"""
        if not matches:
            return 0.0
        total_conceded = sum(m.get('conceded', 0) for m in matches[:5])
        return total_conceded / min(len(matches), 5)
    
    def _calculate_clean_sheet_rate(self, matches: List[Dict]) -> float:
        """Calculate clean sheet rate"""
        if not matches:
            return 0.0
        clean_sheets = sum(1 for m in matches if m.get('conceded', 0) == 0)
        return clean_sheets / len(matches)
    
    def _calculate_scoring_rate(self, matches: List[Dict]) -> float:
        """Calculate matches where team scored"""
        if not matches:
            return 0.0
        scored = sum(1 for m in matches if m.get('scored', 0) > 0)
        return scored / len(matches)
    
    def _calculate_momentum(self, matches: List[Dict]) -> str:
        """Calculate team momentum"""
        if not matches or len(matches) < 3:
            return "Unknown"
        
        recent_3 = matches[:3]
        wins = sum(1 for m in recent_3 if m.get('result') == 'W')
        draws = sum(1 for m in recent_3 if m.get('result') == 'D')
        
        if wins >= 2:
            return "Strong Positive"
        elif wins == 1 and draws >= 1:
            return "Positive"
        elif draws >= 2:
            return "Stable"
        else:
            return "Negative"
