"""
Enhanced Double Chance Configuration
Optimized thresholds and weights for better results
"""

from dataclasses import dataclass, field
from typing import Dict
import os

@dataclass
class DoubleChanceConfigEnhanced:
    """Enhanced Configuration for Double Chance Prediction System"""
    
    # LOWERED Prediction Thresholds (more realistic)
    STRONG_1X_THRESHOLD: float = 0.62   # 62%+ probability = Strong 1X (was 70%)
    MODERATE_1X_THRESHOLD: float = 0.52  # 52-62% = Moderate 1X (was 60%)
    STRONG_X2_THRESHOLD: float = 0.62   # 62%+ probability = Strong X2 (was 70%)
    MODERATE_X2_THRESHOLD: float = 0.52  # 52-62% = Moderate X2 (was 60%)
    DRAW_LIKELIHOOD_THRESHOLD: float = 0.25  # 25%+ draw chance (was 30%)
    
    # LOWERED Confidence Levels (more realistic)
    CONFIDENCE_HIGH_THRESHOLD: float = 0.62    # 62%+ = High confidence (was 75%)
    CONFIDENCE_MEDIUM_THRESHOLD: float = 0.52  # 52-62% = Medium confidence (was 65%)
    # Below 52% = Low confidence (was 65%)
    
    # Enhanced Feature Weights for 1X Prediction
    WEIGHTS_1X: Dict[str, float] = field(default_factory=lambda: {
        'home_win_rate': 0.28,           # 28% - Increased (home advantage)
        'draw_rate_combined': 0.22,      # 22% - Increased (draw is half of 1X)
        'away_loss_rate': 0.22,          # 22% - Increased
        'h2h_1x_rate': 0.18,            # 18% - Slightly decreased
        'home_unbeaten_rate': 0.10      # 10% - Decreased
    })
    
    # Enhanced Feature Weights for X2 Prediction
    WEIGHTS_X2: Dict[str, float] = field(default_factory=lambda: {
        'away_win_rate': 0.26,           # 26% - Increased
        'draw_rate_combined': 0.24,      # 24% - Increased (draw is half of X2)
        'home_loss_rate': 0.22,          # 22% - Increased
        'h2h_x2_rate': 0.18,            # 18% - Slightly decreased
        'away_unbeaten_rate': 0.10      # 10% - Decreased
    })
    
    # Data Requirements
    MIN_H2H_MATCHES: int = 2  # Relaxed from 3
    MIN_TEAM_MATCHES: int = 5
    RECENT_FORM_MATCHES: int = 5
    
    # Updated League Statistics (more accurate)
    LEAGUE_DRAW_RATES: Dict[str, float] = field(default_factory=lambda: {
        'Premier League': 0.26,
        'Bundesliga': 0.23,
        'La Liga': 0.27,
        'Serie A': 0.29,
        'Ligue 1': 0.28,
        'Eredivisie': 0.25,
        'Championship': 0.27,
        'Default': 0.26
    })
    
    LEAGUE_HOME_WIN_RATES: Dict[str, float] = field(default_factory=lambda: {
        'Premier League': 0.46,
        'Bundesliga': 0.44,
        'La Liga': 0.46,
        'Serie A': 0.45,
        'Ligue 1': 0.47,
        'Eredivisie': 0.52,
        'Championship': 0.43,
        'Default': 0.46
    })
    
    # Enhanced Context Adjustments
    DERBY_HOME_BOOST: float = 0.06      # Increased from 0.05
    HIGH_STAKES_DRAW_BOOST: float = 0.10  # Increased from 0.08
    UNDERDOG_X2_BOOST: float = 0.08     # Increased from 0.07
    FAVORITE_1X_BOOST: float = 0.07     # Increased from 0.06
    INJURY_PENALTY: float = -0.04       # Less severe (was -0.05)
    BAD_WEATHER_DRAW_BOOST: float = 0.07  # Increased from 0.06
    
    # Form Bonuses (NEW!)
    EXCELLENT_FORM_BONUS: float = 0.05   # Excellent recent form
    POOR_FORM_PENALTY: float = -0.04     # Poor recent form
    MOMENTUM_BONUS: float = 0.03         # Winning streak
    
    # Form Analysis
    GOOD_FORM_THRESHOLD: int = 3  # 3+ wins in last 5
    BAD_FORM_THRESHOLD: int = 3   # 3+ losses in last 5
    UNBEATEN_THRESHOLD: int = 3   # 3+ unbeaten
    
    # Output Settings
    LOG_LEVEL: str = 'INFO'
    LOG_FILE: str = 'logs/doublechance_enhanced.log'
    
    def __post_init__(self):
        """Validate configuration"""
        # Validate 1X weights
        weight_sum_1x = sum(self.WEIGHTS_1X.values())
        if abs(weight_sum_1x - 1.0) > 0.01:
            raise ValueError(f"1X weights must sum to 1.0, currently sum to {weight_sum_1x}")
        
        # Validate X2 weights
        weight_sum_x2 = sum(self.WEIGHTS_X2.values())
        if abs(weight_sum_x2 - 1.0) > 0.01:
            raise ValueError(f"X2 weights must sum to 1.0, currently sum to {weight_sum_x2}")
        
        # Create directories
        os.makedirs('logs', exist_ok=True)

# Global config instance
config = DoubleChanceConfigEnhanced()
