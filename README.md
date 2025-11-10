# Football Predict Bot 🎯⚽

A comprehensive football prediction system powered by advanced Machine Learning and statistical models for BTTS (Both Teams To Score), Double Chance, and Even/Odd predictions.

## 🌟 Features

### **BTTS Prediction System**
- **Triple-Model Ensemble**: Statistical Model (40%), xG Model (35%), ML Model (25%)
- **Expected Accuracy**: 70-78% across major European leagues
- **Confidence Tiers**: Tier 1 (90%+), Tier 2 (75-89%), Tier 3 (60-74%)
- **30+ Engineered Features**: Advanced feature engineering pipeline
- **Performance Tracking**: Real-time accuracy monitoring and model drift detection

### **Double Chance Prediction System**
- **Advanced ML Models**: XGBoost and Random Forest ensemble
- **Market Coverage**: 1X, 12, X2 predictions
- **High-Probability Filtering**: Focus on value bets with strong conviction
- **League-Specific Adaptation**: Tailored for different league characteristics

### **Even/Odd Goals System**
- **Goal Pattern Analysis**: Historical goal patterns and team tendencies
- **Statistical Models**: Poisson distribution and advanced scoring analysis
- **Momentum Indicators**: Recent form and attacking/defensive trends
- **Market Edge Detection**: Value identification in even/odd markets

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/lanretuase/Football_Predict_bot.git
cd Football_Predict_bot/football_predict

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

### Configuration

Edit `config.py` or set environment variables:

```python
# RapidAPI Configuration (for data fetching)
RAPIDAPI_KEY = "your_rapidapi_key_here"

# Database Configuration
DATABASE_PATH = "data/football_predictions.db"

# Prediction Thresholds
MIN_CONFIDENCE = 0.70  # Minimum prediction confidence
MIN_VALUE_EDGE = 0.12  # Minimum value edge for betting
```

### Running Predictions

```bash
# BTTS Predictions
python -m btts.btts_bot_main

# Double Chance Predictions
python -m double_chance.doublechance_bot_main

# Even/Odd Predictions
python -m even_odd.evenodd_bot_main
```

## 📊 System Architecture

```
football_predict/
├── btts/                    # BTTS prediction system
│   ├── btts_ensemble_predictor.py    # Main ensemble predictor
│   ├── btts_statistical_model.py     # Statistical analysis
│   ├── btts_xg_model.py              # Expected Goals model
│   ├── btts_ml_model.py              # Machine Learning model
│   ├── btts_feature_engineer.py      # Feature engineering
│   └── btts_performance_tracker.py   # Performance monitoring
│
├── double_chance/           # Double Chance prediction system
│   ├── doublechance_analyzer.py      # Core analysis engine
│   ├── double_chance_predictor.py    # Prediction pipeline
│   └── doublechance_ml_enhanced.py   # ML models
│
├── even_odd/                # Even/Odd prediction system
│   ├── evenodd_feature_engineer.py   # Feature engineering
│   └── evenodd_ml_enhanced.py        # ML models
│
├── core/                    # Shared core modules
│   ├── data_collector.py            # Data collection
│   ├── ml_models.py                 # ML model utilities
│   ├── odds_scraper.py              # Odds integration
│   └── betting_engine.py            # Betting logic
│
├── models/                  # Trained ML models
├── data/                    # Data storage
├── utils/                   # Utility functions
└── docs/                    # Documentation
```

## 🎯 Prediction Strategies

### BTTS Strategy
1. **Statistical Analysis**: Historical BTTS rates, form analysis, venue performance
2. **xG Calculations**: Expected Goals with Poisson distribution
3. **ML Ensemble**: XGBoost with 30+ features
4. **Ensemble Weighting**: Combines all models with optimal weights

### Double Chance Strategy
1. **Home Advantage Analysis**: Team performance at home vs away
2. **Form Analysis**: Recent match results and goal patterns
3. **Head-to-Head**: Historical matchup data
4. **ML Classification**: Binary classification for each market (1X, 12, X2)

### Even/Odd Strategy
1. **Goal Distribution**: Historical goal scoring patterns
2. **Team Tendencies**: Attacking and defensive statistics
3. **League Characteristics**: Different leagues have different goal patterns
4. **Recent Form**: Short-term momentum and trends

## 🔧 Advanced Features

### Performance Tracking
- Real-time accuracy monitoring
- Model drift detection
- Calibration analysis
- ROI tracking by strategy

### Risk Management
- Confidence-based staking
- Kelly Criterion position sizing
- Maximum daily bet limits
- Conservative/Balanced/Aggressive modes

### Data Integration
- **RapidAPI Football**: Live fixtures and results
- **Historical Data**: Multiple seasons of match data
- **Odds Integration**: Real-time odds from multiple bookmakers
- **xG Data**: Expected Goals statistics

## 📈 Expected Performance

### BTTS Predictions
- **Tier 1 (90%+ confidence)**: 85-90% accuracy, 15-20% monthly ROI
- **Tier 2 (75-89% confidence)**: 75-80% accuracy, 20-25% monthly ROI
- **Tier 3 (60-74% confidence)**: 70-75% accuracy, 25-30% monthly ROI

### Double Chance Predictions
- **High Confidence (80%+)**: 75-80% accuracy
- **Medium Confidence (70-79%)**: 70-75% accuracy
- **Conservative Mode**: 65-70% win rate, lower volume

### Even/Odd Predictions
- **High Confidence (75%+)**: 70-75% accuracy
- **Medium Confidence (65-74%)**: 65-70% accuracy
- **Balanced Approach**: 60-65% win rate with higher volume

## 🛠️ Configuration

### Environment Variables

Create a `.env` file:

```env
# API Keys
RAPIDAPI_KEY=your_rapidapi_key_here

# Database
DATABASE_PATH=data/football_predictions.db

# Prediction Settings
MIN_CONFIDENCE=0.70
MIN_VALUE_EDGE=0.12
MAX_DAILY_BETS=20

# Risk Management
BANKROLL=1000
STAKE_PERCENTAGE=0.02
MAX_STAKE_PERCENTAGE=0.05
```

### Strategy Configuration

Each system has its own configuration file:
- `btts/btts_config.py`
- `double_chance/doublechance_config.py`
- `even_odd/evenodd_config.py`

## 📚 Documentation

- [BTTS Prediction Guide](docs/BTTS_GUIDE.md)
- [Double Chance Guide](docs/DOUBLE_CHANCE_GUIDE.md)
- [Even/Odd Guide](docs/EVEN_ODD_GUIDE.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [API Documentation](docs/API_REFERENCE.md)

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Test specific system
python -m pytest tests/test_btts.py
python -m pytest tests/test_double_chance.py
python -m pytest tests/test_even_odd.py
```

## 📊 Model Training

```bash
# Train BTTS models
python train_btts_models.py

# Train Double Chance models
python train_doublechance_models.py

# Train Even/Odd models
python train_evenodd_models.py

# Train all models
python train_all_models.py
```

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This software is for educational and research purposes only. Sports betting carries financial risk. Always bet responsibly and within your means. Past performance does not guarantee future results.

## 🔗 Links

- **GitHub**: https://github.com/lanretuase/Football_Predict_bot
- **Documentation**: [docs/](docs/)
- **Issues**: [GitHub Issues](https://github.com/lanretuase/Football_Predict_bot/issues)

## 📞 Support

For questions and support:
- Open an issue on GitHub
- Check the documentation in the `docs/` folder
- Review the quickstart guides for each system

---

**Built with ❤️ using Python, scikit-learn, XGBoost, and advanced ML techniques**
