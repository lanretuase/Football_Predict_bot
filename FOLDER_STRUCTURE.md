# Football Predict Bot - Folder Structure

Complete organizational structure for GitHub deployment.

```
football_predict/
│
├── README.md                           # Main documentation
├── LICENSE                             # MIT License
├── QUICKSTART.md                       # Quick start guide
├── CONTRIBUTING.md                     # Contribution guidelines
├── FOLDER_STRUCTURE.md                 # This file
├── .gitignore                          # Git ignore rules
├── .env.example                        # Environment template
├── .dockerignore                       # Docker ignore rules
│
├── requirements.txt                    # Python dependencies
├── setup.py                            # Package setup
├── config.py                           # Main configuration
├── __init__.py                         # Package initialization
│
├── Dockerfile                          # Docker container config
├── docker-compose.yml                  # Docker Compose orchestration
├── Makefile                            # Build automation
│
├── run_predictions.py                  # Main prediction runner
├── train_all_models.py                 # Model training script
├── organize_files.py                   # File organization utility
│
├── btts/                               # BTTS Prediction System
│   ├── __init__.py
│   ├── btts_config.py                  # BTTS configuration
│   ├── btts_ensemble_predictor.py      # Main ensemble predictor
│   ├── btts_statistical_model.py       # Statistical analysis model
│   ├── btts_xg_model.py                # Expected Goals model
│   ├── btts_ml_model.py                # Machine Learning model
│   ├── btts_feature_engineer.py        # Feature engineering
│   ├── btts_performance_tracker.py     # Performance monitoring
│   ├── btts_main_predictor.py          # Main prediction pipeline
│   ├── btts_bot_main.py                # Bot entry point
│   ├── btts_bot_example.py             # Usage example
│   └── btts_ml_enhanced.py             # Enhanced ML implementation
│
├── double_chance/                      # Double Chance System
│   ├── __init__.py
│   ├── doublechance_config.py          # Configuration
│   ├── doublechance_config_enhanced.py # Enhanced config
│   ├── doublechance_analyzer.py        # Core analyzer
│   ├── double_chance_predictor.py      # Prediction pipeline
│   ├── doublechance_bot_main.py        # Bot entry point
│   ├── doublechance_bot_example.py     # Usage example
│   └── doublechance_ml_enhanced.py     # ML implementation
│
├── even_odd/                           # Even/Odd Prediction System
│   ├── __init__.py
│   ├── evenodd_config.py               # Configuration
│   ├── evenodd_feature_engineer.py     # Feature engineering
│   ├── evenodd_bot_main.py             # Bot entry point
│   ├── evenodd_bot_example.py          # Usage example
│   └── evenodd_ml_enhanced.py          # ML implementation
│
├── core/                               # Core Shared Modules
│   ├── __init__.py
│   ├── data_collector.py               # Data collection from APIs
│   ├── ml_models.py                    # ML model utilities
│   ├── odds_scraper.py                 # Odds integration
│   ├── betting_engine.py               # Betting logic & slip generation
│   └── database.py                     # Database operations
│
├── utils/                              # Utility Functions
│   ├── __init__.py
│   ├── logger.py                       # Logging utilities
│   ├── helpers.py                      # Helper functions
│   ├── validators.py                   # Input validation
│   └── fetch_odds.py                   # Odds fetching utilities
│
├── models/                             # Trained ML Models
│   ├── btts/
│   │   ├── btts_advanced.pkl
│   │   ├── btts_model_info.json
│   │   └── btts_feature_names.pkl
│   ├── double_chance/
│   │   ├── xgb_double_chance_1x.pkl
│   │   ├── xgb_double_chance_12.pkl
│   │   ├── xgb_double_chance_x2.pkl
│   │   └── rf_*.pkl
│   └── even_odd/
│       ├── xgb_even_odd.pkl
│       └── rf_even_odd.pkl
│
├── data/                               # Data Storage
│   ├── football_predictions.db         # SQLite database
│   ├── performance_tracking.db         # Performance metrics
│   ├── historical/                     # Historical match data
│   └── odds/                           # Odds data
│
├── docs/                               # Documentation
│   ├── DEPLOYMENT.md                   # Deployment guide
│   ├── API_REFERENCE.md                # API documentation
│   ├── BTTS_GUIDE.md                   # BTTS system guide
│   ├── DOUBLE_CHANCE_GUIDE.md          # Double Chance guide
│   └── EVEN_ODD_GUIDE.md               # Even/Odd guide
│
├── tests/                              # Test Suite
│   ├── __init__.py
│   ├── test_btts.py                    # BTTS tests
│   ├── test_double_chance.py           # Double Chance tests
│   ├── test_even_odd.py                # Even/Odd tests
│   ├── test_core.py                    # Core module tests
│   └── test_utils.py                   # Utility tests
│
├── logs/                               # Log Files
│   ├── football_predict.log            # Main log
│   ├── btts.log                        # BTTS specific logs
│   ├── double_chance.log               # Double Chance logs
│   └── even_odd.log                    # Even/Odd logs
│
├── exports/                            # Prediction Exports
│   ├── btts_predictions_YYYYMMDD.json
│   ├── btts_predictions_YYYYMMDD.csv
│   ├── double_chance_predictions_*.json
│   └── even_odd_predictions_*.json
│
├── cache/                              # Cached Data
│   └── api_cache/                      # API response cache
│
└── backups/                            # Backups
    ├── models/                         # Model backups
    └── data/                           # Data backups
```

## Module Descriptions

### BTTS (Both Teams To Score)
- **Ensemble approach**: Combines statistical, xG, and ML models
- **Confidence tiers**: Tier 1 (90%+), Tier 2 (75-89%), Tier 3 (60-74%)
- **30+ engineered features**: Advanced feature engineering
- **Performance tracking**: Real-time accuracy monitoring

### Double Chance
- **Three markets**: 1X (Home or Draw), 12 (Home or Away), X2 (Draw or Away)
- **XGBoost & Random Forest**: Ensemble ML approach
- **League adaptation**: Tailored for different leagues
- **High-probability focus**: Conservative betting strategy

### Even/Odd
- **Goal pattern analysis**: Historical goal scoring patterns
- **Team tendencies**: Attack/defense statistics
- **Momentum indicators**: Recent form analysis
- **Poisson modeling**: Statistical goal distribution

### Core Modules
- **Data Collector**: Fetches data from RapidAPI (API-Football)
- **ML Models**: Centralized ML utilities (XGBoost, Random Forest, LightGBM)
- **Betting Engine**: Kelly Criterion, slip generation, value betting
- **Database**: SQLite with SQLAlchemy ORM

### Utilities
- **Logger**: Structured logging with rotation
- **Helpers**: Kelly Criterion, value edge, ROI calculations
- **Validators**: Input validation, odds validation, slip validation
- **Fetch Odds**: Real-time odds integration

## File Naming Conventions

### Python Files
- **Modules**: `lowercase_with_underscores.py`
- **Classes**: `PascalCase` inside files
- **Functions**: `lowercase_with_underscores`

### Data Files
- **Exports**: `system_predictions_YYYYMMDD_HHMMSS.{json|csv}`
- **Models**: `{algorithm}_{system}_{variant}.pkl`
- **Logs**: `{system}_YYYYMMDD.log`

### Documentation
- **Guides**: `UPPERCASE.md` (README, LICENSE, etc.)
- **Technical**: `lowercase.md` in docs/ folder

## Key Configuration Files

### `.env`
Environment variables for API keys, credentials, and settings.

### `config.py`
Central configuration hub - imports from .env, provides Python objects.

### System Configs
- `btts/btts_config.py`: BTTS-specific settings
- `double_chance/doublechance_config.py`: Double Chance settings
- `even_odd/evenodd_config.py`: Even/Odd settings

## Data Flow

```
RapidAPI → Data Collector → Feature Engineer → ML Models
                                                     ↓
                                            Ensemble Predictor
                                                     ↓
                                            Betting Engine
                                                     ↓
                                    Generate Slips + Export
                                                     ↓
                                         Performance Tracker
```

## Development Workflow

1. **Clone** → 2. **Setup Environment** → 3. **Configure API** → 
4. **Train Models** → 5. **Run Predictions** → 6. **Monitor Performance**

## Deployment Options

1. **Local**: Python virtual environment
2. **Docker**: Single container or compose
3. **Cloud**: AWS, GCP, Azure, Heroku
4. **Serverless**: AWS Lambda, Google Cloud Functions

## Maintenance

### Daily
- Run predictions
- Check logs
- Monitor API usage

### Weekly
- Review accuracy
- Check model drift
- Analyze betting performance

### Monthly
- Retrain models
- Database cleanup
- Update dependencies
- Backup data

## GitHub Repository Structure

When deployed to GitHub:

```
https://github.com/lanretuase/Football_Predict_bot
│
├── football_predict/           # This entire folder
├── .github/
│   ├── workflows/              # CI/CD pipelines
│   │   ├── tests.yml           # Run tests on push
│   │   └── deploy.yml          # Auto-deploy
│   └── ISSUE_TEMPLATE/         # Issue templates
└── README.md                   # Repository README
```

## Version Control

### What to Commit
- All `.py` files
- Configuration templates (`.env.example`)
- Documentation
- Tests
- Requirements files
- Docker files

### What NOT to Commit
- `.env` (actual credentials)
- `data/*.db` (databases)
- `models/*.pkl` (large model files - use Git LFS or cloud storage)
- `logs/` (log files)
- `cache/` (cached data)
- `__pycache__/` (Python cache)

## CI/CD Integration

GitHub Actions workflow automatically:
- Runs tests on every push
- Checks code quality (linting)
- Builds Docker images
- Deploys to production (on main branch)

## Getting Started

See [QUICKSTART.md](QUICKSTART.md) for detailed setup instructions.

## Questions?

Open an issue or check the documentation in `docs/` folder.
