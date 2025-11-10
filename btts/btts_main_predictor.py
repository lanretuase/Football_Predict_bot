"""
BTTS Main Predictor - Complete System Orchestrator
Integrates with RapidAPI, processes data, and generates predictions
"""

import pandas as pd
import numpy as np
import requests
import sqlite3
import json
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
import asyncio
import time
from dataclasses import asdict

from btts_config import config, LEAGUE_ID_MAPPING
from btts_ensemble_predictor import BTTSEnsemblePredictor, BTTSPrediction
from btts_statistical_model import TeamBTTSStats
from btts_xg_model import TeamXGStats
from btts_ml_model import MLFeatures

# Configure logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BTTSDataCollector:
    """Handles data collection from RapidAPI and other sources"""
    
    def __init__(self):
        self.headers = {
            'X-RapidAPI-Key': config.RAPIDAPI_KEY,
            'X-RapidAPI-Host': config.RAPIDAPI_HOST
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
    def get_upcoming_fixtures(self, days_ahead: int = 7) -> List[Dict]:
        """Get upcoming fixtures for the next N days"""
        try:
            logger.info(f"🔍 Fetching upcoming fixtures for next {days_ahead} days...")
            
            fixtures = []
            end_date = datetime.now() + timedelta(days=days_ahead)
            
            # Get fixtures for major leagues
            for league_id, league_name in LEAGUE_ID_MAPPING.items():
                try:
                    url = f"{config.RAPIDAPI_BASE_URL}fixtures"
                    params = {
                        'league': league_id,
                        'season': datetime.now().year,
                        'from': datetime.now().strftime('%Y-%m-%d'),
                        'to': end_date.strftime('%Y-%m-%d')
                    }
                    
                    response = self.session.get(url, params=params)
                    response.raise_for_status()
                    
                    data = response.json()
                    if data.get('response'):
                        for fixture in data['response']:
                            fixture_data = {
                                'fixture_id': fixture['fixture']['id'],
                                'league': league_name,
                                'league_id': league_id,
                                'home_team': fixture['teams']['home']['name'],
                                'away_team': fixture['teams']['away']['name'],
                                'home_team_id': fixture['teams']['home']['id'],
                                'away_team_id': fixture['teams']['away']['id'],
                                'match_date': datetime.fromisoformat(
                                    fixture['fixture']['date'].replace('Z', '+00:00')
                                ),
                                'venue': fixture['fixture']['venue']['name'],
                                'status': fixture['fixture']['status']['short']
                            }
                            fixtures.append(fixture_data)
                    
                    # Rate limiting
                    time.sleep(0.5)
                    
                except Exception as e:
                    logger.warning(f"⚠️ Error fetching fixtures for {league_name}: {e}")
                    continue
            
            logger.info(f"✅ Found {len(fixtures)} upcoming fixtures")
            return fixtures
            
        except Exception as e:
            logger.error(f"❌ Error fetching fixtures: {e}")
            return []
    
    def get_team_statistics(self, team_id: int, league_id: int, season: int = None) -> Dict:
        """Get comprehensive team statistics"""
        try:
            if not season:
                season = datetime.now().year
            
            url = f"{config.RAPIDAPI_BASE_URL}teams/statistics"
            params = {
                'team': team_id,
                'league': league_id,
                'season': season
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            if data.get('response'):
                stats = data['response']
                
                # Extract relevant statistics
                team_stats = {
                    'team_id': team_id,
                    'league_id': league_id,
                    'season': season,
                    'matches_played': stats['fixtures']['played']['total'],
                    'goals_scored_total': stats['goals']['for']['total']['total'],
                    'goals_conceded_total': stats['goals']['against']['total']['total'],
                    'goals_scored_home': stats['goals']['for']['total']['home'],
                    'goals_conceded_home': stats['goals']['against']['total']['home'],
                    'goals_scored_away': stats['goals']['for']['total']['away'],
                    'goals_conceded_away': stats['goals']['against']['total']['away'],
                    'clean_sheets_total': stats['clean_sheet']['total'],
                    'clean_sheets_home': stats['clean_sheet']['home'],
                    'clean_sheets_away': stats['clean_sheet']['away'],
                    'last_updated': datetime.now()
                }
                
                # Calculate averages
                matches_played = team_stats['matches_played']
                if matches_played > 0:
                    team_stats['goals_scored_avg'] = team_stats['goals_scored_total'] / matches_played
                    team_stats['goals_conceded_avg'] = team_stats['goals_conceded_total'] / matches_played
                    team_stats['clean_sheet_rate'] = team_stats['clean_sheets_total'] / matches_played
                else:
                    team_stats['goals_scored_avg'] = 0.0
                    team_stats['goals_conceded_avg'] = 0.0
                    team_stats['clean_sheet_rate'] = 0.0
                
                return team_stats
            
            return {}
            
        except Exception as e:
            logger.error(f"❌ Error fetching team statistics for team {team_id}: {e}")
            return {}
    
    def get_team_recent_matches(self, team_id: int, last_n: int = 20) -> List[Dict]:
        """Get team's recent matches with results"""
        try:
            url = f"{config.RAPIDAPI_BASE_URL}fixtures"
            params = {
                'team': team_id,
                'last': last_n,
                'status': 'FT'
            }
            
            response = self.session.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            matches = []
            
            if data.get('response'):
                for fixture in data['response']:
                    home_team_id = fixture['teams']['home']['id']
                    away_team_id = fixture['teams']['away']['id']
                    home_goals = fixture['goals']['home']
                    away_goals = fixture['goals']['away']
                    
                    # Determine if this team was home or away
                    is_home = (team_id == home_team_id)
                    
                    match_data = {
                        'fixture_id': fixture['fixture']['id'],
                        'match_date': datetime.fromisoformat(
                            fixture['fixture']['date'].replace('Z', '+00:00')
                        ),
                        'opponent_id': away_team_id if is_home else home_team_id,
                        'opponent_name': fixture['teams']['away']['name'] if is_home else fixture['teams']['home']['name'],
                        'venue': 'home' if is_home else 'away',
                        'goals_for': home_goals if is_home else away_goals,
                        'goals_against': away_goals if is_home else home_goals,
                        'result': self._determine_result(
                            home_goals if is_home else away_goals,
                            away_goals if is_home else home_goals
                        ),
                        'btts': 1 if (home_goals > 0 and away_goals > 0) else 0
                    }
                    matches.append(match_data)
            
            return matches
            
        except Exception as e:
            logger.error(f"❌ Error fetching recent matches for team {team_id}: {e}")
            return []
    
    def _determine_result(self, goals_for: int, goals_against: int) -> str:
        """Determine match result (W/D/L)"""
        if goals_for > goals_against:
            return 'W'
        elif goals_for == goals_against:
            return 'D'
        else:
            return 'L'

class BTTSDatabase:
    """Handles database operations for BTTS predictions"""
    
    def __init__(self):
        self.db_path = config.DATABASE_PATH
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database tables"""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Team statistics table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS team_statistics (
                        team_id INTEGER,
                        league_id INTEGER,
                        season INTEGER,
                        matches_played INTEGER,
                        goals_scored_total INTEGER,
                        goals_conceded_total INTEGER,
                        goals_scored_avg REAL,
                        goals_conceded_avg REAL,
                        clean_sheet_rate REAL,
                        last_updated TIMESTAMP,
                        PRIMARY KEY (team_id, league_id, season)
                    )
                ''')
                
                # Team matches table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS team_matches (
                        fixture_id INTEGER,
                        team_id INTEGER,
                        match_date TIMESTAMP,
                        opponent_id INTEGER,
                        venue TEXT,
                        goals_for INTEGER,
                        goals_against INTEGER,
                        result TEXT,
                        btts INTEGER,
                        PRIMARY KEY (fixture_id, team_id)
                    )
                ''')
                
                # BTTS predictions table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS btts_predictions (
                        prediction_id TEXT PRIMARY KEY,
                        fixture_id INTEGER,
                        home_team TEXT,
                        away_team TEXT,
                        league TEXT,
                        match_date TIMESTAMP,
                        final_probability REAL,
                        final_confidence REAL,
                        recommendation TEXT,
                        confidence_tier TEXT,
                        statistical_prob REAL,
                        xg_prob REAL,
                        ml_prob REAL,
                        key_factors TEXT,
                        reasoning TEXT,
                        risk_assessment TEXT,
                        data_quality_score REAL,
                        prediction_timestamp TIMESTAMP,
                        actual_result INTEGER,
                        is_correct INTEGER
                    )
                ''')
                
                conn.commit()
                logger.info("✅ Database initialized successfully")
                
        except Exception as e:
            logger.error(f"❌ Error initializing database: {e}")
    
    def save_team_statistics(self, team_stats: Dict):
        """Save team statistics to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT OR REPLACE INTO team_statistics 
                    (team_id, league_id, season, matches_played, goals_scored_total,
                     goals_conceded_total, goals_scored_avg, goals_conceded_avg,
                     clean_sheet_rate, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    team_stats['team_id'], team_stats['league_id'], team_stats['season'],
                    team_stats['matches_played'], team_stats['goals_scored_total'],
                    team_stats['goals_conceded_total'], team_stats['goals_scored_avg'],
                    team_stats['goals_conceded_avg'], team_stats['clean_sheet_rate'],
                    team_stats['last_updated']
                ))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"❌ Error saving team statistics: {e}")
    
    def save_team_matches(self, team_id: int, matches: List[Dict]):
        """Save team matches to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                for match in matches:
                    cursor.execute('''
                        INSERT OR REPLACE INTO team_matches
                        (fixture_id, team_id, match_date, opponent_id, venue,
                         goals_for, goals_against, result, btts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        match['fixture_id'], team_id, match['match_date'],
                        match['opponent_id'], match['venue'], match['goals_for'],
                        match['goals_against'], match['result'], match['btts']
                    ))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"❌ Error saving team matches: {e}")
    
    def save_btts_prediction(self, prediction: BTTSPrediction):
        """Save BTTS prediction to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                prediction_id = f"{prediction.home_team}_{prediction.away_team}_{prediction.match_date.strftime('%Y%m%d')}"
                
                cursor.execute('''
                    INSERT OR REPLACE INTO btts_predictions
                    (prediction_id, home_team, away_team, league, match_date,
                     final_probability, final_confidence, recommendation, confidence_tier,
                     statistical_prob, xg_prob, ml_prob, key_factors, reasoning,
                     risk_assessment, data_quality_score, prediction_timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    prediction_id, prediction.home_team, prediction.away_team,
                    prediction.league, prediction.match_date, prediction.final_probability,
                    prediction.final_confidence, prediction.recommendation, prediction.confidence_tier,
                    prediction.statistical_prediction.get('probability', 0.0),
                    prediction.xg_prediction.get('probability', 0.0),
                    prediction.ml_prediction.get('probability', 0.0),
                    json.dumps(prediction.key_factors), prediction.reasoning,
                    prediction.risk_assessment, prediction.data_quality_score,
                    prediction.prediction_timestamp
                ))
                
                conn.commit()
                logger.info(f"💾 Saved prediction: {prediction_id}")
                
        except Exception as e:
            logger.error(f"❌ Error saving prediction: {e}")
    
    def get_team_btts_stats(self, team_id: int, league_id: int) -> Dict:
        """Get team BTTS statistics from database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Get recent matches for BTTS calculation
                cursor.execute('''
                    SELECT venue, goals_for, goals_against, btts, match_date
                    FROM team_matches 
                    WHERE team_id = ?
                    ORDER BY match_date DESC
                    LIMIT 20
                ''', (team_id,))
                
                matches = cursor.fetchall()
                
                if not matches:
                    return {}
                
                # Calculate BTTS statistics
                total_matches = len(matches)
                btts_matches = sum(1 for match in matches if match[3] == 1)
                
                # Last 6 matches
                l6_matches = matches[:6]
                btts_l6 = sum(1 for match in l6_matches if match[3] == 1)
                
                # Last 10 matches
                l10_matches = matches[:10]
                btts_l10 = sum(1 for match in l10_matches if match[3] == 1)
                
                # Home/Away splits
                home_matches = [m for m in matches if m[0] == 'home']
                away_matches = [m for m in matches if m[0] == 'away']
                
                home_btts = sum(1 for match in home_matches if match[3] == 1) if home_matches else 0
                away_btts = sum(1 for match in away_matches if match[3] == 1) if away_matches else 0
                
                # Goal averages
                goals_scored_avg = sum(match[1] for match in matches) / total_matches
                goals_conceded_avg = sum(match[2] for match in matches) / total_matches
                
                return {
                    'btts_rate_l6': btts_l6 / len(l6_matches) if l6_matches else 0.0,
                    'btts_rate_l10': btts_l10 / len(l10_matches) if l10_matches else 0.0,
                    'btts_rate_l20': btts_matches / total_matches,
                    'btts_rate_home': home_btts / len(home_matches) if home_matches else 0.0,
                    'btts_rate_away': away_btts / len(away_matches) if away_matches else 0.0,
                    'goals_scored_avg': goals_scored_avg,
                    'goals_conceded_avg': goals_conceded_avg,
                    'matches_played': total_matches,
                    'home_matches': len(home_matches),
                    'away_matches': len(away_matches)
                }
                
        except Exception as e:
            logger.error(f"❌ Error getting team BTTS stats: {e}")
            return {}

class BTTSMainPredictor:
    """Main BTTS prediction system orchestrator"""
    
    def __init__(self):
        self.data_collector = BTTSDataCollector()
        self.database = BTTSDatabase()
        self.ensemble_predictor = BTTSEnsemblePredictor()
        
        logger.info("🚀 BTTS Main Predictor initialized")
    
    async def run_daily_predictions(self, days_ahead: int = 3) -> List[BTTSPrediction]:
        """Run daily BTTS predictions for upcoming matches"""
        try:
            logger.info(f"🎯 Starting daily BTTS predictions for next {days_ahead} days...")
            
            # Get upcoming fixtures
            fixtures = self.data_collector.get_upcoming_fixtures(days_ahead)
            
            if not fixtures:
                logger.warning("⚠️ No upcoming fixtures found")
                return []
            
            predictions = []
            
            for fixture in fixtures[:config.MAX_PREDICTIONS_PER_DAY]:  # Limit predictions
                try:
                    logger.info(f"🔍 Processing: {fixture['home_team']} vs {fixture['away_team']}")
                    
                    # Collect team data
                    match_data = await self._collect_match_data(fixture)
                    
                    if not match_data:
                        logger.warning(f"⚠️ Insufficient data for {fixture['home_team']} vs {fixture['away_team']}")
                        continue
                    
                    # Generate prediction
                    prediction = self.ensemble_predictor.predict_match_btts(
                        home_team=fixture['home_team'],
                        away_team=fixture['away_team'],
                        league=fixture['league'],
                        match_date=fixture['match_date'],
                        match_data=match_data
                    )
                    
                    # Only include high-confidence predictions
                    if prediction.final_confidence >= config.TIER_3_CONFIDENCE:
                        predictions.append(prediction)
                        
                        # Save to database
                        self.database.save_btts_prediction(prediction)
                        
                        logger.info(f"✅ Generated prediction: {prediction.recommendation} "
                                  f"({prediction.final_probability:.1%}, {prediction.confidence_tier})")
                    else:
                        logger.info(f"⚠️ Low confidence prediction skipped: {prediction.final_confidence:.1%}")
                    
                    # Rate limiting
                    await asyncio.sleep(1)
                    
                except Exception as e:
                    logger.error(f"❌ Error processing fixture {fixture['home_team']} vs {fixture['away_team']}: {e}")
                    continue
            
            logger.info(f"🎉 Daily predictions complete: {len(predictions)} predictions generated")
            return predictions
            
        except Exception as e:
            logger.error(f"❌ Error in daily predictions: {e}")
            return []
    
    async def _collect_match_data(self, fixture: Dict) -> Optional[Dict]:
        """Collect comprehensive data for a match"""
        try:
            home_team_id = fixture['home_team_id']
            away_team_id = fixture['away_team_id']
            league_id = fixture['league_id']
            
            # Get team statistics
            home_stats = self.data_collector.get_team_statistics(home_team_id, league_id)
            away_stats = self.data_collector.get_team_statistics(away_team_id, league_id)
            
            if not home_stats or not away_stats:
                return None
            
            # Save statistics to database
            self.database.save_team_statistics(home_stats)
            self.database.save_team_statistics(away_stats)
            
            # Get recent matches
            home_matches = self.data_collector.get_team_recent_matches(home_team_id)
            away_matches = self.data_collector.get_team_recent_matches(away_team_id)
            
            # Save matches to database
            self.database.save_team_matches(home_team_id, home_matches)
            self.database.save_team_matches(away_team_id, away_matches)
            
            # Get BTTS statistics from database
            home_btts_stats = self.database.get_team_btts_stats(home_team_id, league_id)
            away_btts_stats = self.database.get_team_btts_stats(away_team_id, league_id)
            
            # Combine all data
            match_data = {
                'home_team_data': {**home_stats, **home_btts_stats},
                'away_team_data': {**away_stats, **away_btts_stats},
                'home_team_xg': {
                    'xg_per_match': home_stats.get('goals_scored_avg', 0.0) * 0.9,  # Approximate xG
                    'xga_per_match': home_stats.get('goals_conceded_avg', 0.0) * 0.9,
                    'matches_with_xg': home_stats.get('matches_played', 0)
                },
                'away_team_xg': {
                    'xg_per_match': away_stats.get('goals_scored_avg', 0.0) * 0.9,
                    'xga_per_match': away_stats.get('goals_conceded_avg', 0.0) * 0.9,
                    'matches_with_xg': away_stats.get('matches_played', 0)
                },
                'league_goals_avg': 2.5,  # Default league average
                'match_importance': 0.5,  # Default importance
                'weather_impact': 0.0     # Default weather
            }
            
            return match_data
            
        except Exception as e:
            logger.error(f"❌ Error collecting match data: {e}")
            return None
    
    def generate_daily_report(self, predictions: List[BTTSPrediction]) -> str:
        """Generate a comprehensive daily report"""
        try:
            if not predictions:
                return "📊 No BTTS predictions generated today."
            
            report_lines = [
                f"🎯 BTTS DAILY PREDICTIONS REPORT - {datetime.now().strftime('%Y-%m-%d')}",
                f"{'='*60}",
                f"📈 Total Predictions: {len(predictions)}",
                ""
            ]
            
            # Group by confidence tier
            tier_counts = {}
            for pred in predictions:
                tier_counts[pred.confidence_tier] = tier_counts.get(pred.confidence_tier, 0) + 1
            
            report_lines.append("📊 Confidence Distribution:")
            for tier, count in sorted(tier_counts.items()):
                report_lines.append(f"   {tier}: {count} predictions")
            
            report_lines.append("")
            report_lines.append("🔥 TOP PREDICTIONS:")
            report_lines.append("-" * 40)
            
            # Sort by confidence and show top predictions
            top_predictions = sorted(predictions, key=lambda x: x.final_confidence, reverse=True)[:10]
            
            for i, pred in enumerate(top_predictions, 1):
                match_time = pred.match_date.strftime('%H:%M')
                report_lines.append(
                    f"{i:2d}. {pred.home_team} vs {pred.away_team} ({match_time})"
                )
                report_lines.append(
                    f"    {pred.league} | {pred.recommendation} ({pred.final_probability:.1%}) "
                    f"| {pred.confidence_tier} ({pred.final_confidence:.1%})"
                )
                report_lines.append(f"    💡 {pred.reasoning[:100]}...")
                report_lines.append("")
            
            # Performance summary if available
            performance = self.ensemble_predictor.get_performance_summary()
            if performance.get('total_predictions', 0) > 0:
                report_lines.extend([
                    "📈 RECENT PERFORMANCE:",
                    "-" * 20,
                    f"Overall Accuracy: {performance['overall_accuracy']:.1%}",
                    f"Total Predictions: {performance['total_predictions']}",
                    ""
                ])
            
            return "\n".join(report_lines)
            
        except Exception as e:
            logger.error(f"❌ Error generating daily report: {e}")
            return f"❌ Error generating report: {str(e)}"

# Main execution
async def main():
    """Main execution function"""
    try:
        logger.info("🚀 Starting BTTS Main Predictor...")
        
        # Initialize predictor
        predictor = BTTSMainPredictor()
        
        # Run daily predictions
        predictions = await predictor.run_daily_predictions(days_ahead=3)
        
        # Generate and display report
        report = predictor.generate_daily_report(predictions)
        print(report)
        
        # Save report to file
        report_file = f"reports/btts_report_{datetime.now().strftime('%Y%m%d')}.txt"
        os.makedirs("reports", exist_ok=True)
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"📄 Report saved to {report_file}")
        logger.info("✅ BTTS Main Predictor completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Error in main execution: {e}")

if __name__ == "__main__":
    # Run the main predictor
    asyncio.run(main())
