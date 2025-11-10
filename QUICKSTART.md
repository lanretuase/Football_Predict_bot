# Quick Start Guide

Get the Football Predict Bot up and running in 5 minutes!

## 1. Clone Repository

```bash
git clone https://github.com/lanretuase/Football_Predict_bot.git
cd Football_Predict_bot/football_predict
```

## 2. Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

## 3. Configure API Key

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your RapidAPI key
# RAPIDAPI_KEY=your_key_here
```

Get your API key:
1. Sign up at https://rapidapi.com
2. Subscribe to API-Football: https://rapidapi.com/api-sports/api/api-football
3. Copy your API key

## 4. Train Models (First Time)

```bash
python train_all_models.py
```

This will train BTTS, Double Chance, and Even/Odd models.

## 5. Run Predictions

### All Systems

```bash
python run_predictions.py --system all
```

### Specific System

```bash
# BTTS only
python run_predictions.py --system btts

# Double Chance only
python run_predictions.py --system double_chance

# Even/Odd only
python run_predictions.py --system even_odd
```

### Specific Leagues

```bash
# Premier League (39) and La Liga (140)
python run_predictions.py --system all --leagues 39,140
```

## 6. View Results

Results are saved in the `exports/` folder:
- JSON format for programmatic access
- CSV format for Excel/spreadsheets
- Betting slips ready to use

## Common League IDs

- **39**: Premier League (England)
- **140**: La Liga (Spain)
- **78**: Bundesliga (Germany)
- **135**: Serie A (Italy)
- **61**: Ligue 1 (France)
- **2**: Champions League
- **3**: Europa League

## Configuration

Edit `config.py` or `.env` to customize:

```python
# Minimum confidence for predictions
MIN_CONFIDENCE = 0.70

# Minimum value edge for bets
MIN_VALUE_EDGE = 0.12

# Bankroll management
BANKROLL = 1000
STAKE_PERCENTAGE = 0.02
```

## Example Output

```
==============================================================
FOOTBALL PREDICT BOT
==============================================================
Started at: 2024-11-10 20:30:00
System: all
Min Confidence: 0.70

==============================================================
RUNNING BTTS PREDICTIONS
==============================================================
Loading data for Premier League...
Analyzing 10 upcoming fixtures...
Generated 6 high-confidence BTTS predictions

Match: Arsenal vs Chelsea
Prediction: BTTS Yes
Confidence: 85.3%
Tier: Tier 1 (Excellent)
Recommended Odds: 1.85+
Stake: $20 (2% of bankroll)

[OK] BTTS predictions completed

==============================================================
PREDICTIONS COMPLETED
==============================================================
Completed at: 2024-11-10 20:32:15

Check exports/ folder for results
```

## Troubleshooting

### API Connection Issues

```bash
# Test API connection
python -c "from core.data_collector import test_connection; test_connection()"
```

### Model Not Found

```bash
# Retrain models
python train_all_models.py
```

### Import Errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## Next Steps

1. **Read Documentation**: Check `docs/` folder for detailed guides
2. **Customize Settings**: Adjust `config.py` for your needs
3. **Set Up Automation**: Schedule predictions with cron/Task Scheduler
4. **Track Performance**: Use performance tracking to monitor accuracy

## Using Docker (Alternative)

```bash
# Build image
docker-compose build

# Run container
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

## Need Help?

- **Documentation**: See `docs/` folder
- **API Reference**: `docs/API_REFERENCE.md`
- **Issues**: https://github.com/lanretuase/Football_Predict_bot/issues
- **Examples**: Check `examples/` folder

Happy Predicting! 🎯⚽
