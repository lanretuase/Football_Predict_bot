"""
Double Chance Prediction Bot Configuration
Predicts 1X (Home Win or Draw) and X2 (Draw or Away Win) markets
"""

from dataclasses import dataclass, field
from typing import Dict
import os

@dataclass
class DoubleChanceConfig:
    """Configuration for Double Chance Prediction System"""
    
    # Prediction Thresholds (OPTIMIZED - Lowered for better results)
    STRONG_1X_THRESHOLD: float = 0.55   # 55%+ probability = Strong 1X
    MODERATE_1X_THRESHOLD: float = 0.40  # 40-55% = Moderate 1X (RELAXED)
    STRONG_X2_THRESHOLD: float = 0.55   # 55%+ probability = Strong X2
    MODERATE_X2_THRESHOLD: float = 0.40  # 40-55% = Moderate X2 (RELAXED)
    DRAW_LIKELIHOOD_THRESHOLD: float = 0.25  # 25%+ draw chance (was 30%)
    
    # Confidence Levels (OPTIMIZED - More realistic)
    CONFIDENCE_HIGH_THRESHOLD: float = 0.55    # 55%+ = High confidence (RELAXED)
    CONFIDENCE_MEDIUM_THRESHOLD: float = 0.42  # 42-55% = Medium confidence (RELAXED)
    # Below 42% = Low confidence
    
    # Feature Weights for 1X Prediction (OPTIMIZED - must sum to 1.0)
    WEIGHTS_1X: Dict[str, float] = field(default_factory=lambda: {
        'home_win_rate': 0.28,           # 28% - Home team win history (increased)
        'draw_rate_combined': 0.24,      # 24% - Both teams draw tendency (increased - draw is half of 1X!)
        'away_loss_rate': 0.22,          # 22% - Away team loss history (increased)
        'h2h_1x_rate': 0.16,            # 16% - H2H 1X outcomes (decreased)
        'home_unbeaten_rate': 0.10      # 10% - Home team unbeaten streak (decreased)
    })
    
    # Feature Weights for X2 Prediction (OPTIMIZED - must sum to 1.0)
    WEIGHTS_X2: Dict[str, float] = field(default_factory=lambda: {
        'away_win_rate': 0.26,           # 26% - Away team win history (increased)
        'draw_rate_combined': 0.26,      # 26% - Both teams draw tendency (increased - draw is half of X2!)
        'home_loss_rate': 0.22,          # 22% - Home team loss history (increased)
        'h2h_x2_rate': 0.16,            # 16% - H2H X2 outcomes (decreased)
        'away_unbeaten_rate': 0.10      # 10% - Away team unbeaten streak (decreased)
    })
    
    # Data Requirements (RELAXED for better coverage)
    MIN_H2H_MATCHES: int = 2  # Reduced from 3 (more forgiving)
    MIN_TEAM_MATCHES: int = 5
    RECENT_FORM_MATCHES: int = 5  # Last 5 matches for form
    
    # League Average Statistics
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
    
    # Context Adjustments
    DERBY_HOME_BOOST: float = 0.05      # Derbies favor home team
    HIGH_STAKES_DRAW_BOOST: float = 0.08  # Important matches = more draws
    UNDERDOG_X2_BOOST: float = 0.07     # Underdogs tend to park the bus
    FAVORITE_1X_BOOST: float = 0.06     # Favorites rarely lose at home
    INJURY_PENALTY: float = -0.05       # Key injuries reduce confidence
    BAD_WEATHER_DRAW_BOOST: float = 0.06  # Bad weather = more draws
    
    # Form Analysis
    GOOD_FORM_THRESHOLD: int = 3  # 3+ wins in last 5 = good form
    BAD_FORM_THRESHOLD: int = 3   # 3+ losses in last 5 = bad form
    UNBEATEN_THRESHOLD: int = 3   # 3+ unbeaten = strong form
    
    # Output Settings
    LOG_LEVEL: str = 'INFO'
    LOG_FILE: str = 'logs/doublechance.log'
    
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
config = DoubleChanceConfig()
