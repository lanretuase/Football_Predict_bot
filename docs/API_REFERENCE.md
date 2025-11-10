# API Reference

## Core Modules

### Data Collector

```python
from core.data_collector import DataCollector

# Initialize
collector = DataCollector(api_key="your_rapidapi_key")

# Fetch fixtures
fixtures = collector.get_upcoming_fixtures(league_id=39)

# Get historical data
historical = collector.get_historical_matches(
    league_id=39,
    season=2024,
    limit=100
)

# Get team statistics
team_stats = collector.get_team_statistics(team_id=33)
```

### ML Models

```python
from core.ml_models import MLPredictor

# Initialize predictor
predictor = MLPredictor(model_type='xgboost')

# Train model
predictor.train(X_train, y_train)

# Make prediction
prediction = predictor.predict(features)
confidence = predictor.predict_proba(features)
```

### Betting Engine

```python
from core.betting_engine import BettingEngine

# Initialize engine
engine = BettingEngine(
    bankroll=1000,
    min_confidence=0.70,
    use_kelly=True
)

# Calculate stake
stake = engine.calculate_stake(
    probability=0.75,
    odds=2.0
)

# Generate betting slip
slip = engine.generate_slip(
    predictions=predictions,
    target_odds=10.0
)
```

## BTTS Module

### Ensemble Predictor

```python
from btts.btts_ensemble_predictor import BTTSEnsemblePredictor

# Initialize
predictor = BTTSEnsemblePredictor()

# Make prediction
result = predictor.predict(
    home_team="Arsenal",
    away_team="Chelsea",
    league_id=39
)

# Result structure
{
    'prediction': 'Yes',  # or 'No'
    'confidence': 0.85,
    'statistical_score': 0.82,
    'xg_score': 0.88,
    'ml_score': 0.85,
    'tier': 'Tier 1',
    'recommended_stake': 2.5
}
```

### Statistical Model

```python
from btts.btts_statistical_model import BTTSStatisticalModel

model = BTTSStatisticalModel()

# Analyze team
analysis = model.analyze_team(
    team_id=33,
    league_id=39,
    venue='home'  # or 'away'
)

# Calculate BTTS probability
prob = model.calculate_btts_probability(
    home_team_id=33,
    away_team_id=34
)
```

### xG Model

```python
from btts.btts_xg_model import BTTSxGModel

model = BTTSxGModel()

# Calculate expected goals
xg = model.calculate_xg(
    team_stats=team_stats,
    opponent_stats=opponent_stats
)

# BTTS probability from xG
btts_prob = model.xg_to_btts_probability(
    home_xg=1.5,
    away_xg=1.2
)
```

### Feature Engineer

```python
from btts.btts_feature_engineer import BTTSFeatureEngineer

engineer = BTTSFeatureEngineer()

# Create features for match
features = engineer.create_match_features(
    home_team_stats=home_stats,
    away_team_stats=away_stats,
    historical_h2h=h2h_data
)

# Feature names
feature_names = engineer.get_feature_names()
```

## Double Chance Module

### Analyzer

```python
from double_chance.doublechance_analyzer import DoubleChanceAnalyzer

analyzer = DoubleChanceAnalyzer()

# Analyze match
analysis = analyzer.analyze_match(
    home_team="Liverpool",
    away_team="Manchester United",
    league_id=39
)

# Get predictions for all markets
predictions = analyzer.predict_all_markets(match_data)
# Returns: {'1X': prob, '12': prob, 'X2': prob}
```

### Predictor

```python
from double_chance.double_chance_predictor import DoubleChancePredictor

predictor = DoubleChancePredictor()

# Predict specific market
prediction = predictor.predict(
    features=features,
    market='1X'  # or '12', 'X2'
)
```

## Even/Odd Module

### Feature Engineer

```python
from even_odd.evenodd_feature_engineer import EvenOddFeatureEngineer

engineer = EvenOddFeatureEngineer()

# Create features
features = engineer.create_features(
    home_team_data=home_data,
    away_team_data=away_data
)

# Analyze goal patterns
patterns = engineer.analyze_goal_patterns(
    recent_matches=matches
)
```

### ML Enhanced

```python
from even_odd.evenodd_ml_enhanced import EvenOddMLPredictor

predictor = EvenOddMLPredictor()

# Train models
predictor.train(training_data)

# Predict
result = predictor.predict(features)
# Returns: {'prediction': 'Even', 'confidence': 0.72}
```

## Utilities

### Helpers

```python
from utils.helpers import (
    calculate_kelly_stake,
    calculate_value_edge,
    get_confidence_tier
)

# Kelly Criterion
stake = calculate_kelly_stake(
    probability=0.75,
    odds=2.0,
    fraction=0.25
)

# Value edge
edge = calculate_value_edge(
    predicted_prob=0.75,
    odds=2.0
)

# Confidence tier
tier = get_confidence_tier(0.85)
# Returns: "Tier 1 (Excellent)"
```

### Validators

```python
from utils.validators import (
    validate_prediction,
    validate_odds,
    validate_betting_slip
)

# Validate prediction
is_valid = validate_prediction(prediction_dict)

# Validate odds
is_valid_odds = validate_odds(2.5)

# Validate betting slip
is_valid_slip = validate_betting_slip(slip_dict)
```

## Configuration

### Loading Config

```python
from config import (
    RAPIDAPI_KEY,
    MIN_CONFIDENCE,
    BANKROLL,
    LEAGUES
)

# Use configuration
api_key = RAPIDAPI_KEY
min_conf = MIN_CONFIDENCE
```

### Custom Configuration

```python
import os
from config import BotConfig

# Override settings
os.environ['MIN_CONFIDENCE'] = '0.75'
os.environ['BANKROLL'] = '2000'

# Reload config
import importlib
import config
importlib.reload(config)
```

## Database

### Using Database

```python
from core.database import Database

db = Database()

# Save prediction
db.save_prediction(
    match_id=12345,
    prediction='BTTS Yes',
    confidence=0.85,
    system='btts'
)

# Get predictions
predictions = db.get_predictions(
    system='btts',
    min_confidence=0.70
)

# Update result
db.update_result(
    prediction_id=1,
    actual_result='Yes',
    won=True
)
```

## Performance Tracking

```python
from btts.btts_performance_tracker import PerformanceTracker

tracker = PerformanceTracker()

# Track prediction
tracker.add_prediction(
    prediction='Yes',
    confidence=0.85,
    actual='Yes'
)

# Get statistics
stats = tracker.get_statistics()
# Returns accuracy, ROI, win rate, etc.

# Check model drift
drift_detected = tracker.check_drift()
```

## Error Handling

All modules raise custom exceptions:

```python
from core.exceptions import (
    APIError,
    ModelError,
    ValidationError,
    ConfigurationError
)

try:
    prediction = predictor.predict(features)
except ValidationError as e:
    print(f"Invalid input: {e}")
except ModelError as e:
    print(f"Model error: {e}")
except APIError as e:
    print(f"API error: {e}")
```

## Logging

```python
from utils.logger import get_logger

logger = get_logger(__name__)

logger.info("Making prediction")
logger.warning("Low confidence prediction")
logger.error("Prediction failed", exc_info=True)
```

## Examples

### Complete Prediction Workflow

```python
from core.data_collector import DataCollector
from btts.btts_ensemble_predictor import BTTSEnsemblePredictor
from core.betting_engine import BettingEngine

# 1. Fetch data
collector = DataCollector()
fixtures = collector.get_upcoming_fixtures(league_id=39)

# 2. Make predictions
predictor = BTTSEnsemblePredictor()
predictions = []

for fixture in fixtures:
    result = predictor.predict(
        home_team=fixture['home_team'],
        away_team=fixture['away_team'],
        league_id=fixture['league_id']
    )
    predictions.append(result)

# 3. Generate betting slips
engine = BettingEngine(bankroll=1000)
slips = engine.generate_slips(
    predictions=predictions,
    target_odds=[8.0, 10.0, 12.0]
)

# 4. Display results
for slip in slips:
    print(f"Slip: {slip['selections']}")
    print(f"Odds: {slip['total_odds']:.2f}")
    print(f"Stake: ${slip['stake']:.2f}")
    print(f"Potential return: ${slip['potential_return']:.2f}\n")
```

## Rate Limiting

RapidAPI has rate limits. Handle appropriately:

```python
from time import sleep
from core.data_collector import DataCollector

collector = DataCollector()

for fixture in fixtures:
    data = collector.get_match_data(fixture_id)
    sleep(1)  # Respect rate limits
```

## Caching

Enable caching for better performance:

```python
from config import ENABLE_CACHE

if ENABLE_CACHE:
    # Data will be cached automatically
    data = collector.get_team_statistics(team_id=33)
```
