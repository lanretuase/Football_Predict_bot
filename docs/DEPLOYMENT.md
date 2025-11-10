# Deployment Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Git
- RapidAPI account with API-Football subscription

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/lanretuase/Football_Predict_bot.git
cd Football_Predict_bot/football_predict
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# Required: RAPIDAPI_KEY
```

### 5. Initialize Database

```bash
python -c "from core.database import init_database; init_database()"
```

## Configuration

### API Keys

1. **RapidAPI (Required)**
   - Sign up at https://rapidapi.com
   - Subscribe to API-Football
   - Copy your API key to `.env`

2. **Telegram (Optional)**
   - Create bot via @BotFather
   - Get bot token and chat ID
   - Add to `.env` for notifications

### Settings

Edit `config.py` or set environment variables:

- `MIN_CONFIDENCE`: Minimum prediction confidence (default: 0.70)
- `MIN_VALUE_EDGE`: Minimum value edge for bets (default: 0.12)
- `BANKROLL`: Starting bankroll amount
- `STAKE_PERCENTAGE`: Base stake percentage (Kelly Criterion)

## Training Models

### First-Time Setup

```bash
# Train all models
python train_all_models.py

# Or train specific systems
python -m btts.btts_ml_model --train
python -m double_chance.doublechance_ml_enhanced --train
python -m even_odd.evenodd_ml_enhanced --train
```

### Scheduled Retraining

Models should be retrained periodically with new data:

```bash
# Set up cron job (Linux/Mac)
crontab -e

# Add line to retrain weekly (Sunday 2am)
0 2 * * 0 /path/to/venv/bin/python /path/to/train_all_models.py

# Windows Task Scheduler
# Create task to run train_all_models.py weekly
```

## Running the Bot

### BTTS Predictions

```bash
python -m btts.btts_bot_main
```

### Double Chance Predictions

```bash
python -m double_chance.doublechance_bot_main
```

### Even/Odd Predictions

```bash
python -m even_odd.evenodd_bot_main
```

### Run All Systems

```bash
python main.py
```

## Production Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
```

```bash
# Build image
docker build -t football-predict .

# Run container
docker run -d \
  --name football-predict \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  --env-file .env \
  football-predict
```

### Systemd Service (Linux)

Create `/etc/systemd/system/football-predict.service`:

```ini
[Unit]
Description=Football Predict Bot
After=network.target

[Service]
Type=simple
User=your_user
WorkingDirectory=/path/to/football_predict
ExecStart=/path/to/venv/bin/python main.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl enable football-predict
sudo systemctl start football-predict
sudo systemctl status football-predict
```

### Process Manager (PM2)

```bash
# Install PM2
npm install -g pm2

# Start bot
pm2 start main.py --name football-predict --interpreter python3

# Auto-restart on system boot
pm2 startup
pm2 save
```

## Monitoring

### Logs

```bash
# View logs
tail -f logs/football_predict.log

# With PM2
pm2 logs football-predict

# With Docker
docker logs -f football-predict
```

### Performance Tracking

Check performance dashboard:

```bash
python -m utils.performance_dashboard
```

Access at `http://localhost:5000`

## Backup

### Database Backup

```bash
# Manual backup
cp data/football_predictions.db backups/backup_$(date +%Y%m%d).db

# Automated daily backup (cron)
0 3 * * * cp /path/to/data/football_predictions.db /path/to/backups/backup_$(date +\%Y\%m\%d).db
```

### Model Backup

```bash
# Backup trained models
tar -czf models_backup_$(date +%Y%m%d).tar.gz models/
```

## Troubleshooting

### Common Issues

**1. API Connection Errors**
```bash
# Test API connection
python -c "from core.data_collector import test_api_connection; test_api_connection()"
```

**2. Database Errors**
```bash
# Reset database
python -c "from core.database import reset_database; reset_database()"
```

**3. Model Loading Errors**
```bash
# Retrain models
python train_all_models.py
```

### Health Check

```bash
# Run system health check
python -c "from utils.health_check import run_health_check; run_health_check()"
```

## Scaling

### Multiple Instances

For high-volume predictions:

1. Use separate instances for each prediction type
2. Share database via PostgreSQL/MySQL
3. Use Redis for caching
4. Load balance with Nginx

### Cloud Deployment

**AWS**
- Use EC2 for compute
- RDS for database
- S3 for backups
- CloudWatch for monitoring

**Google Cloud**
- Compute Engine
- Cloud SQL
- Cloud Storage
- Stackdriver Logging

**Heroku**
```bash
# Create app
heroku create football-predict

# Add database
heroku addons:create heroku-postgresql

# Deploy
git push heroku main
```

## Security

1. **Never commit `.env` file**
2. **Use environment variables for secrets**
3. **Enable SSL for web interfaces**
4. **Restrict database access**
5. **Regular security updates**

```bash
# Update dependencies
pip install --upgrade -r requirements.txt
```

## Maintenance

### Weekly Tasks
- Review prediction accuracy
- Check model drift
- Analyze betting performance
- Update data sources

### Monthly Tasks
- Retrain models
- Database cleanup
- Backup verification
- Performance optimization

## Support

For issues:
1. Check logs
2. Review documentation
3. Open GitHub issue
4. Contact maintainer

## Updates

```bash
# Pull latest changes
git pull origin main

# Update dependencies
pip install --upgrade -r requirements.txt

# Retrain models with new code
python train_all_models.py
```
