"""
Configuration for Even/Odd Goals Prediction Bot
Predicts whether goals will be Even (0,2,4,6...) or Odd (1,3,5,7...)
For: Team A, Team B, and Total Match Goals
"""

from dataclasses import dataclass, field
from typing import List, Dict
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class EvenOddConfig:
    """Configuration for Even/Odd Goals Prediction System"""
    
    # API Configuration (optional - for future use)
    RAPIDAPI_KEY: str = os.getenv('RAPIDAPI_KEY', '8985b70e57mshd41b7a425d11a6fp128db8jsnd6bb384f4c8c')
    RAPIDAPI_BASE_URL: str = 'https://api-football-v1.p.rapidapi.com/v3/'
    RAPIDAPI_HOST: str = 'api-football-v1.p.rapidapi.com'
    
    # Telegram Configuration
    TELEGRAM_ENABLED: bool = os.getenv('TELEGRAM_ENABLED', 'false').lower() == 'true'
    TELEGRAM_BOT_TOKEN: str = os.getenv('TELEGRAM_BOT_TOKEN', '')
    TELEGRAM_CHAT_ID: str = os.getenv('TELEGRAM_CHAT_ID', '')
    
    # Database Configuration
    DATABASE_PATH: str = 'data/evenodd_predictions.db'
    
    # Prediction Parameters
    MIN_H2H_MATCHES: int = 3  # Minimum head-to-head matches required
    MIN_RECENT_MATCHES: int = 5  # Number of recent matches to analyze
    
    # Feature Weights for TEAM predictions (must sum to 1.0)
    TEAM_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'h2h_team_pattern': 0.25,      # H2H pattern for specific team
        'team_recent_form': 0.35,       # Team's recent even/odd pattern
        'opponent_defense': 0.20,       # Opponent's defensive pattern
        'home_away_factor': 0.10,       # Home/away influence
        'match_context': 0.10           # Context (derby, fatigue, etc.)
    })
    
    # Feature Weights for TOTAL MATCH predictions (must sum to 1.0)
    MATCH_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'h2h_total_pattern': 0.30,      # H2H total goals pattern
        'combined_offense': 0.25,       # Both teams' offensive patterns
        'combined_defense': 0.20,       # Both teams' defensive patterns
        'league_avg': 0.15,             # League average goals
        'match_context': 0.10           # Context factors
    })
    
    # Confidence Thresholds
    CONFIDENCE_HIGH_THRESHOLD: float = 0.70    # 70%+ = High confidence
    CONFIDENCE_MEDIUM_THRESHOLD: float = 0.60  # 60-70% = Medium confidence
    # Below 60% = Low confidence
    
    # Even/Odd Classification Thresholds
    EVEN_STRONG_THRESHOLD: float = 0.65   # If even probability > 65%, strong even prediction
    ODD_STRONG_THRESHOLD: float = 0.65    # If odd probability > 65%, strong odd prediction
    # Between 35-65% = Uncertain/Balanced
    
    # Data Analysis Parameters
    RECENT_FORM_WEIGHT_DECAY: float = 0.85  # Exponential decay for older matches
    HOME_GOAL_BOOST: float = 1.08           # 8% boost for home team goals
    AWAY_GOAL_PENALTY: float = 0.92         # 8% penalty for away team goals
    
    # Goal Range Classifications
    LOW_SCORING_THRESHOLD: float = 2.0      # Avg goals < 2.0 = low scoring
    HIGH_SCORING_THRESHOLD: float = 3.0     # Avg goals > 3.0 = high scoring
    
    # Match Context Factors
    DERBY_IMPACT: float = 0.05              # Derby matches tend to be tighter
    FATIGUE_IMPACT: float = 0.04            # Fatigue reduces goals
    MUST_WIN_BOOST: float = 0.06            # Must-win matches = more goals
    WEATHER_IMPACT: float = 0.03            # Bad weather = fewer goals
    
    # Statistical Patterns
    CONSECUTIVE_EVEN_WEIGHT: float = 1.15   # Boost if team has consecutive even pattern
    CONSECUTIVE_ODD_WEIGHT: float = 1.15    # Boost if team has consecutive odd pattern
    ALTERNATING_PATTERN_WEIGHT: float = 0.95 # Slight penalty for alternating pattern
    
    # Leagues to Track (can be expanded)
    LEAGUES: List[Dict[str, any]] = field(default_factory=lambda: [
        {'name': 'Premier League', 'country': 'England', 'league_id': 39},
        {'name': 'La Liga', 'country': 'Spain', 'league_id': 140},
        {'name': 'Bundesliga', 'country': 'Germany', 'league_id': 78},
        {'name': 'Serie A', 'country': 'Italy', 'league_id': 135},
        {'name': 'Ligue 1', 'country': 'France', 'league_id': 61},
        {'name': 'Eredivisie', 'country': 'Netherlands', 'league_id': 88},
        {'name': 'Championship', 'country': 'England', 'league_id': 40},
        {'name': 'UEFA Champions League', 'country': 'World', 'league_id': 2},
        {'name': 'UEFA Europa League', 'country': 'World', 'league_id': 3},
    ])
    
    # Output Settings
    SAVE_PREDICTIONS: bool = True
    PREDICTION_OUTPUT_PATH: str = 'outputs/evenodd_predictions.json'
    EXPORT_CSV: bool = True
    CSV_OUTPUT_PATH: str = 'outputs/evenodd_predictions.csv'
    
    # Logging
    LOG_LEVEL: str = 'INFO'  # DEBUG, INFO, WARNING, ERROR
    LOG_FILE: str = 'logs/evenodd_bot.log'
    
    # Performance Tracking
    TRACK_PERFORMANCE: bool = True
    PERFORMANCE_DB_PATH: str = 'data/evenodd_performance.db'
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        # Validate team weights sum to 1.0
        team_weight_sum = sum(self.TEAM_WEIGHTS.values())
        if abs(team_weight_sum - 1.0) > 0.01:
            raise ValueError(f"Team weights must sum to 1.0, currently sum to {team_weight_sum}")
        
        # Validate match weights sum to 1.0
        match_weight_sum = sum(self.MATCH_WEIGHTS.values())
        if abs(match_weight_sum - 1.0) > 0.01:
            raise ValueError(f"Match weights must sum to 1.0, currently sum to {match_weight_sum}")
        
        # Validate thresholds
        if not (0 < self.CONFIDENCE_MEDIUM_THRESHOLD < self.CONFIDENCE_HIGH_THRESHOLD < 1):
            raise ValueError("Invalid confidence thresholds")
        
        # Create necessary directories
        os.makedirs('data', exist_ok=True)
        os.makedirs('outputs', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('models', exist_ok=True)

# Global configuration instance
config = EvenOddConfig()
