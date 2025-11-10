"""
Football Predict Bot - Main Configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =====================
# BASE PATHS
# =====================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
EXPORTS_DIR = BASE_DIR / "exports"
CACHE_DIR = BASE_DIR / "cache"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, EXPORTS_DIR, CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =====================
# API CONFIGURATION
# =====================

# RapidAPI Configuration
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY", "")
RAPIDAPI_HOST = "api-football-v1.p.rapidapi.com"
RAPIDAPI_BASE_URL = f"https://{RAPIDAPI_HOST}/v3/"

# Alternative APIs
SPORTMONKS_API_KEY = os.getenv("SPORTMONKS_API_KEY", "")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")

# =====================
# DATABASE CONFIGURATION
# =====================

DATABASE_PATH = DATA_DIR / "football_predictions.db"
PERFORMANCE_DB_PATH = DATA_DIR / "performance_tracking.db"
DATABASE_BACKUP_PATH = BASE_DIR / "backups"

# =====================
# PREDICTION SETTINGS
# =====================

# Global prediction thresholds
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.70"))
MIN_VALUE_EDGE = float(os.getenv("MIN_VALUE_EDGE", "0.12"))
MAX_DAILY_PREDICTIONS = int(os.getenv("MAX_DAILY_PREDICTIONS", "50"))
MAX_DAILY_BETS = int(os.getenv("MAX_DAILY_BETS", "20"))

# =====================
# RISK MANAGEMENT
# =====================

BANKROLL = float(os.getenv("BANKROLL", "1000"))
STAKE_PERCENTAGE = float(os.getenv("STAKE_PERCENTAGE", "0.02"))
MAX_STAKE_PERCENTAGE = float(os.getenv("MAX_STAKE_PERCENTAGE", "0.05"))
STOP_LOSS_PERCENTAGE = float(os.getenv("STOP_LOSS_PERCENTAGE", "0.10"))

# Kelly Criterion settings
USE_KELLY_CRITERION = True
KELLY_FRACTION = 0.25  # Fractional Kelly for more conservative staking

# =====================
# LEAGUE CONFIGURATION
# =====================

# Major European Leagues
LEAGUES = {
    39: {"name": "Premier League", "country": "England"},
    140: {"name": "La Liga", "country": "Spain"},
    78: {"name": "Bundesliga", "country": "Germany"},
    135: {"name": "Serie A", "country": "Italy"},
    61: {"name": "Ligue 1", "country": "France"},
    2: {"name": "Champions League", "country": "Europe"},
    3: {"name": "Europa League", "country": "Europe"},
    94: {"name": "Primeira Liga", "country": "Portugal"},
    88: {"name": "Eredivisie", "country": "Netherlands"},
    253: {"name": "MLS", "country": "USA"},
}

# Active league IDs
ACTIVE_LEAGUES = [int(lid) for lid in os.getenv("LEAGUES", "39,140,78,135,61").split(",")]

# Seasons
CURRENT_SEASON = int(os.getenv("CURRENT_SEASON", "2024"))
HISTORICAL_SEASONS = [int(s) for s in os.getenv("HISTORICAL_SEASONS", "2023,2022,2021").split(",")]

# =====================
# DATA COLLECTION
# =====================

DATA_REFRESH_INTERVAL = int(os.getenv("DATA_REFRESH_INTERVAL", "6"))  # hours
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
CACHE_EXPIRY_HOURS = int(os.getenv("CACHE_EXPIRY_HOURS", "24"))

# =====================
# LOGGING CONFIGURATION
# =====================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOGS_DIR / "football_predict.log"
DETAILED_LOGGING = os.getenv("DETAILED_LOGGING", "false").lower() == "true"

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        },
        "detailed": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": LOG_LEVEL,
            "formatter": "standard",
            "stream": "ext://sys.stdout",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": LOG_LEVEL,
            "formatter": "detailed" if DETAILED_LOGGING else "standard",
            "filename": str(LOG_FILE),
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
        },
    },
    "root": {
        "level": LOG_LEVEL,
        "handlers": ["console", "file"],
    },
}

# =====================
# PERFORMANCE TRACKING
# =====================

ENABLE_PERFORMANCE_TRACKING = os.getenv("ENABLE_PERFORMANCE_TRACKING", "true").lower() == "true"
ENABLE_DRIFT_DETECTION = os.getenv("ENABLE_DRIFT_DETECTION", "true").lower() == "true"
MODEL_RETRAIN_INTERVAL = int(os.getenv("MODEL_RETRAIN_INTERVAL", "7"))  # days

# =====================
# NOTIFICATION SETTINGS
# =====================

# Telegram
TELEGRAM_ENABLED = bool(os.getenv("TELEGRAM_BOT_TOKEN"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Email
EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "false").lower() == "true"
EMAIL_CONFIG = {
    "host": os.getenv("EMAIL_HOST", "smtp.gmail.com"),
    "port": int(os.getenv("EMAIL_PORT", "587")),
    "user": os.getenv("EMAIL_USER", ""),
    "password": os.getenv("EMAIL_PASSWORD", ""),
    "recipient": os.getenv("EMAIL_RECIPIENT", ""),
}

# =====================
# ADVANCED SETTINGS
# =====================

ENABLE_EXPERIMENTAL_FEATURES = os.getenv("ENABLE_EXPERIMENTAL_FEATURES", "false").lower() == "true"
ENABLE_PARALLEL_PROCESSING = os.getenv("ENABLE_PARALLEL_PROCESSING", "true").lower() == "true"
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))

# =====================
# MODEL CONFIGURATION
# =====================

# Random seed for reproducibility
RANDOM_SEED = 42

# Model training settings
MODEL_CONFIG = {
    "test_size": 0.2,
    "validation_size": 0.15,
    "cv_folds": 5,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# XGBoost hyperparameters
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 7,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# Random Forest hyperparameters
RF_PARAMS = {
    "n_estimators": 150,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# LightGBM hyperparameters
LGBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": 7,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# =====================
# VALIDATION
# =====================

def validate_config():
    """Validate configuration settings"""
    errors = []
    
    if not RAPIDAPI_KEY:
        errors.append("RAPIDAPI_KEY is required. Please set it in .env file")
    
    if MIN_CONFIDENCE < 0 or MIN_CONFIDENCE > 1:
        errors.append("MIN_CONFIDENCE must be between 0 and 1")
    
    if BANKROLL <= 0:
        errors.append("BANKROLL must be greater than 0")
    
    if errors:
        raise ValueError(f"Configuration errors:\n" + "\n".join(f"- {e}" for e in errors))
    
    return True

# Validate on import
if __name__ != "__main__":
    try:
        validate_config()
    except ValueError as e:
        print(f"⚠️ Configuration Warning: {e}")
