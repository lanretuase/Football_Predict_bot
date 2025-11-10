"""
BTTS Prediction Bot Configuration
Advanced Both Teams to Score prediction system
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class BTTSConfig:
    """Main configuration for BTTS prediction system"""
    
    # API Configuration
    RAPIDAPI_KEY: str = "8985b70e57mshd41b7a425d11a6fp128db8jsnd6bb384f4c8c"
    RAPIDAPI_HOST: str = "api-football-v1.p.rapidapi.com"
    RAPIDAPI_BASE_URL: str = "https://api-football-v1.p.rapidapi.com/v3/"
    
    # Database Configuration
    DATABASE_PATH: str = "data/btts_predictions.db"
    HISTORICAL_DATA_PATH: str = "data/historical_matches.db"
    
    # Model Weights (Ensemble Strategy)
    STATISTICAL_WEIGHT: float = 0.40  # 40% weight
    XG_WEIGHT: float = 0.35           # 35% weight
    ML_WEIGHT: float = 0.25           # 25% weight
    
    # Confidence Thresholds
    TIER_1_CONFIDENCE: float = 0.90   # 90%+ confidence
    TIER_2_CONFIDENCE: float = 0.75   # 75-89% confidence
    TIER_3_CONFIDENCE: float = 0.60   # 60-74% confidence
    
    # Statistical Model Parameters
    BTTS_STRONG_SIGNAL_THRESHOLD: float = 0.70  # 70%+ combined average
    RECENT_FORM_MATCHES: int = 6
    VENUE_FORM_MATCHES: int = 10
    SEASON_FORM_MATCHES: int = 20
    
    # xG Model Parameters
    HIGH_XG_THRESHOLD: float = 1.4
    HIGH_XGA_THRESHOLD: float = 1.2
    COMBINED_XG_THRESHOLD: float = 2.5
    COMBINED_XGA_THRESHOLD: float = 2.0
    
    # ML Model Parameters
    ML_MODEL_PATH: str = "models/btts_ensemble_model.pkl"
    FEATURE_COUNT: int = 30
    CV_FOLDS: int = 5
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    
    # League-Specific BTTS Rates
    LEAGUE_BTTS_RATES: Dict[str, float] = field(default_factory=lambda: {
        # High-scoring leagues (65%+)
        'Bundesliga': 0.70,
        'Eredivisie': 0.68,
        'Scottish Premiership': 0.66,
        
        # Medium-scoring leagues (50-65%)
        'Premier League': 0.60,
        'La Liga': 0.58,
        'Championship': 0.62,
        'Ligue 2': 0.55,
        
        # Low-scoring leagues (<50%)
        'Serie A': 0.50,
        'Ligue 1': 0.48,
        'Primera Division': 0.45,
    })
    
    # League-Specific Adjustments
    LEAGUE_ADJUSTMENTS: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        'Bundesliga': {
            'confidence_boost': 0.05,
            'threshold_reduction': 0.05,
            'xg_multiplier': 1.1
        },
        'Eredivisie': {
            'confidence_boost': 0.04,
            'threshold_reduction': 0.04,
            'xg_multiplier': 1.08
        },
        'Serie A': {
            'confidence_penalty': -0.05,
            'threshold_increase': 0.05,
            'xg_multiplier': 0.95
        },
        'Ligue 1': {
            'confidence_penalty': -0.08,
            'threshold_increase': 0.08,
            'xg_multiplier': 0.92
        }
    })
    
    # Feature Engineering Parameters
    ATTACKING_FEATURES: List[str] = field(default_factory=lambda: [
        'goals_scored_avg', 'shots_per_match', 'shots_on_target_pct',
        'xg_per_match', 'big_chances_created', 'set_piece_goals'
    ])
    
    DEFENSIVE_FEATURES: List[str] = field(default_factory=lambda: [
        'goals_conceded_avg', 'clean_sheet_pct', 'xga_per_match',
        'shots_allowed_per_match', 'big_chances_conceded', 'set_piece_goals_conceded'
    ])
    
    FORM_FEATURES: List[str] = field(default_factory=lambda: [
        'btts_streak', 'scoring_streak', 'conceding_streak', 'performance_trend'
    ])
    
    CONTEXTUAL_FEATURES: List[str] = field(default_factory=lambda: [
        'h2h_btts_rate', 'league_btts_avg', 'home_away_split', 'season_phase'
    ])
    
    # Risk Management
    MAX_PREDICTIONS_PER_DAY: int = 10
    MIN_DATA_QUALITY_MATCHES: int = 10
    MAX_STAKE_PERCENTAGE: float = 0.05  # 5% of bankroll
    
    # Performance Tracking
    PERFORMANCE_HISTORY_PATH: str = "data/btts_performance.json"
    ACCURACY_TARGET: float = 0.70  # 70% target accuracy
    ROI_TARGET: float = 0.15       # 15% monthly ROI target
    
    # Situational Filters
    WEATHER_IMPACT_THRESHOLD: float = 0.15  # Heavy rain/wind penalty
    INJURY_IMPACT_PLAYERS: List[str] = field(default_factory=lambda: ['striker', 'goalkeeper', 'defender'])
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/btts_predictions.log"
    
    def __post_init__(self):
        """Create necessary directories"""
        os.makedirs("data", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        os.makedirs("logs", exist_ok=True)

# Global configuration instance
config = BTTSConfig()

# League mappings for API integration
LEAGUE_ID_MAPPING = {
    # Major European Leagues
    39: 'Premier League',      # England
    140: 'La Liga',           # Spain
    135: 'Serie A',           # Italy
    61: 'Ligue 1',            # France
    78: 'Bundesliga',         # Germany
    88: 'Eredivisie',         # Netherlands
    94: 'Primeira Liga',      # Portugal
    179: 'Scottish Premiership', # Scotland
    144: 'Championship',      # England 2nd tier
    
    # Additional leagues for comprehensive coverage
    2: 'Champions League',
    3: 'Europa League',
    848: 'Conference League',
}

# Reverse mapping for quick lookup
LEAGUE_NAME_TO_ID = {v: k for k, v in LEAGUE_ID_MAPPING.items()}

# Weather condition mappings
WEATHER_CONDITIONS = {
    'clear': 0.0,
    'partly_cloudy': 0.0,
    'cloudy': -0.02,
    'light_rain': -0.05,
    'heavy_rain': -0.15,
    'snow': -0.12,
    'strong_wind': -0.10,
    'extreme_cold': -0.08,
    'extreme_heat': -0.05
}

# Referee impact factors
REFEREE_IMPACT = {
    'lenient': 0.05,    # More flow, higher BTTS
    'average': 0.0,     # No adjustment
    'strict': -0.03,    # More interruptions
    'penalty_prone': 0.08  # More penalties = more goals
}

print("BTTS Configuration loaded successfully")
print(f"Ensemble weights: Statistical {config.STATISTICAL_WEIGHT}, xG {config.XG_WEIGHT}, ML {config.ML_WEIGHT}")
print(f"Confidence tiers: T1 {config.TIER_1_CONFIDENCE}, T2 {config.TIER_2_CONFIDENCE}, T3 {config.TIER_3_CONFIDENCE}")
print(f"Tracking {len(config.LEAGUE_BTTS_RATES)} leagues with specific BTTS rates")
