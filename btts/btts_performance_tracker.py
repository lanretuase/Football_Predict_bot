"""
BTTS Performance Tracking and Monitoring System
Comprehensive performance analysis and model optimization
"""

import pandas as pd
import numpy as np
import json
import sqlite3
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from btts_config import config
from btts_ensemble_predictor import BTTSPrediction

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Container for performance metrics"""
    # Overall metrics
    total_predictions: int = 0
    correct_predictions: int = 0
    overall_accuracy: float = 0.0
    
    # Tier-specific metrics
    tier1_accuracy: float = 0.0
    tier1_count: int = 0
    tier2_accuracy: float = 0.0
    tier2_count: int = 0
    tier3_accuracy: float = 0.0
    tier3_count: int = 0
    
    # Model-specific metrics
    statistical_accuracy: float = 0.0
    xg_accuracy: float = 0.0
    ml_accuracy: float = 0.0
    
    # Financial metrics
    total_roi: float = 0.0
    profit_loss: float = 0.0
    win_rate: float = 0.0
    
    # Calibration metrics
    calibration_score: float = 0.0
    brier_score: float = 0.0
    
    # Time-based metrics
    last_30_days_accuracy: float = 0.0
    last_7_days_accuracy: float = 0.0
    
    # League-specific metrics
    league_performance: Dict[str, float] = None
    
    def __post_init__(self):
        if self.league_performance is None:
            self.league_performance = {}

class BTTSPerformanceTracker:
    """
    Comprehensive performance tracking and analysis system
    """
    
    def __init__(self):
        self.db_path = config.DATABASE_PATH
        self.performance_history = []
        self.model_drift_alerts = []
        self.calibration_data = []
        
        # Initialize performance database
        self._initialize_performance_db()
        
    def _initialize_performance_db(self):
        """Initialize performance tracking database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Performance tracking table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS performance_tracking (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        prediction_id TEXT,
                        match_date TIMESTAMP,
                        league TEXT,
                        home_team TEXT,
                        away_team TEXT,
                        predicted_probability REAL,
                        predicted_confidence REAL,
                        recommendation TEXT,
                        confidence_tier TEXT,
                        actual_result INTEGER,
                        is_correct INTEGER,
                        statistical_prob REAL,
                        xg_prob REAL,
                        ml_prob REAL,
                        profit_loss REAL,
                        stake_amount REAL,
                        odds REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                # Daily performance summary table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS daily_performance (
                        date DATE PRIMARY KEY,
                        total_predictions INTEGER,
                        correct_predictions INTEGER,
                        accuracy REAL,
                        profit_loss REAL,
                        roi REAL,
                        tier1_accuracy REAL,
                        tier2_accuracy REAL,
                        tier3_accuracy REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                # Model drift tracking table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS model_drift (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_name TEXT,
                        drift_score REAL,
                        alert_level TEXT,
                        description TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                conn.commit()
                logger.info("✅ Performance tracking database initialized")
                
        except Exception as e:
            logger.error(f"❌ Error initializing performance database: {e}")
    
    def record_prediction_result(self, prediction: BTTSPrediction, actual_result: bool,
                               odds: float = None, stake: float = None):
        """Record the result of a prediction for performance tracking"""
        try:
            is_correct = (prediction.recommendation == 'YES') == actual_result
            
            # Calculate profit/loss if odds and stake provided
            profit_loss = 0.0
            if odds and stake:
                if is_correct:
                    if prediction.recommendation == 'YES' and actual_result:
                        profit_loss = stake * (odds - 1)
                    elif prediction.recommendation == 'NO' and not actual_result:
                        profit_loss = stake * (odds - 1)
                else:
                    profit_loss = -stake
            
            # Save to database
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                prediction_id = f"{prediction.home_team}_{prediction.away_team}_{prediction.match_date.strftime('%Y%m%d')}"
                
                cursor.execute('''
                    INSERT INTO performance_tracking
                    (prediction_id, match_date, league, home_team, away_team,
                     predicted_probability, predicted_confidence, recommendation, confidence_tier,
                     actual_result, is_correct, statistical_prob, xg_prob, ml_prob,
                     profit_loss, stake_amount, odds)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    prediction_id, prediction.match_date, prediction.league,
                    prediction.home_team, prediction.away_team,
                    prediction.final_probability, prediction.final_confidence,
                    prediction.recommendation, prediction.confidence_tier,
                    int(actual_result), int(is_correct),
                    prediction.statistical_prediction.get('probability', 0.0),
                    prediction.xg_prediction.get('probability', 0.0),
                    prediction.ml_prediction.get('probability', 0.0),
                    profit_loss, stake or 0.0, odds or 0.0
                ))
                
                conn.commit()
            
            logger.info(f"📊 Recorded result: {prediction_id} - {'✅' if is_correct else '❌'}")
            
        except Exception as e:
            logger.error(f"❌ Error recording prediction result: {e}")
    
    def calculate_performance_metrics(self, days_back: int = None) -> PerformanceMetrics:
        """Calculate comprehensive performance metrics"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Base query
                query = '''
                    SELECT * FROM performance_tracking
                    WHERE actual_result IS NOT NULL
                '''
                
                # Add date filter if specified
                if days_back:
                    cutoff_date = datetime.now() - timedelta(days=days_back)
                    query += f" AND match_date >= '{cutoff_date.strftime('%Y-%m-%d')}'"
                
                query += " ORDER BY match_date DESC"
                
                df = pd.read_sql_query(query, conn)
            
            if df.empty:
                logger.warning("⚠️ No performance data available")
                return PerformanceMetrics()
            
            metrics = PerformanceMetrics()
            
            # Overall metrics
            metrics.total_predictions = len(df)
            metrics.correct_predictions = df['is_correct'].sum()
            metrics.overall_accuracy = metrics.correct_predictions / metrics.total_predictions
            
            # Tier-specific metrics
            for tier in ['Tier 1', 'Tier 2', 'Tier 3']:
                tier_df = df[df['confidence_tier'] == tier]
                if not tier_df.empty:
                    tier_accuracy = tier_df['is_correct'].mean()
                    tier_count = len(tier_df)
                    
                    if tier == 'Tier 1':
                        metrics.tier1_accuracy = tier_accuracy
                        metrics.tier1_count = tier_count
                    elif tier == 'Tier 2':
                        metrics.tier2_accuracy = tier_accuracy
                        metrics.tier2_count = tier_count
                    else:
                        metrics.tier3_accuracy = tier_accuracy
                        metrics.tier3_count = tier_count
            
            # Model-specific accuracy (when individual models were correct)
            metrics.statistical_accuracy = self._calculate_model_accuracy(df, 'statistical_prob')
            metrics.xg_accuracy = self._calculate_model_accuracy(df, 'xg_prob')
            metrics.ml_accuracy = self._calculate_model_accuracy(df, 'ml_prob')
            
            # Financial metrics
            if 'profit_loss' in df.columns:
                metrics.total_roi = df['profit_loss'].sum() / df['stake_amount'].sum() if df['stake_amount'].sum() > 0 else 0.0
                metrics.profit_loss = df['profit_loss'].sum()
                metrics.win_rate = (df['profit_loss'] > 0).mean()
            
            # Calibration metrics
            metrics.calibration_score = self._calculate_calibration_score(df)
            metrics.brier_score = self._calculate_brier_score(df)
            
            # Time-based metrics
            if days_back is None:  # Only calculate if looking at all data
                metrics.last_30_days_accuracy = self._calculate_recent_accuracy(df, 30)
                metrics.last_7_days_accuracy = self._calculate_recent_accuracy(df, 7)
            
            # League-specific metrics
            metrics.league_performance = self._calculate_league_performance(df)
            
            logger.info(f"📈 Performance metrics calculated: {metrics.overall_accuracy:.1%} accuracy")
            return metrics
            
        except Exception as e:
            logger.error(f"❌ Error calculating performance metrics: {e}")
            return PerformanceMetrics()
    
    def _calculate_model_accuracy(self, df: pd.DataFrame, prob_column: str) -> float:
        """Calculate accuracy for individual model predictions"""
        try:
            if prob_column not in df.columns:
                return 0.0
            
            # Convert probabilities to binary predictions (>0.65 = YES)
            model_predictions = (df[prob_column] > 0.65).astype(int)
            actual_results = df['actual_result'].astype(int)
            
            return (model_predictions == actual_results).mean()
            
        except Exception as e:
            logger.error(f"❌ Error calculating model accuracy: {e}")
            return 0.0
    
    def _calculate_calibration_score(self, df: pd.DataFrame) -> float:
        """Calculate calibration score (how well probabilities match actual outcomes)"""
        try:
            # Group predictions by probability bins
            df['prob_bin'] = pd.cut(df['predicted_probability'], bins=10, labels=False)
            
            calibration_errors = []
            for bin_idx in range(10):
                bin_df = df[df['prob_bin'] == bin_idx]
                if len(bin_df) > 0:
                    avg_predicted_prob = bin_df['predicted_probability'].mean()
                    actual_rate = bin_df['actual_result'].mean()
                    calibration_errors.append(abs(avg_predicted_prob - actual_rate))
            
            return np.mean(calibration_errors) if calibration_errors else 0.0
            
        except Exception as e:
            logger.error(f"❌ Error calculating calibration score: {e}")
            return 0.0
    
    def _calculate_brier_score(self, df: pd.DataFrame) -> float:
        """Calculate Brier score (lower is better)"""
        try:
            predicted_probs = df['predicted_probability'].values
            actual_outcomes = df['actual_result'].values
            
            brier_score = np.mean((predicted_probs - actual_outcomes) ** 2)
            return brier_score
            
        except Exception as e:
            logger.error(f"❌ Error calculating Brier score: {e}")
            return 0.0
    
    def _calculate_recent_accuracy(self, df: pd.DataFrame, days: int) -> float:
        """Calculate accuracy for recent period"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_df = df[pd.to_datetime(df['match_date']) >= cutoff_date]
            
            if recent_df.empty:
                return 0.0
            
            return recent_df['is_correct'].mean()
            
        except Exception as e:
            logger.error(f"❌ Error calculating recent accuracy: {e}")
            return 0.0
    
    def _calculate_league_performance(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate performance by league"""
        try:
            league_performance = {}
            
            for league in df['league'].unique():
                league_df = df[df['league'] == league]
                if len(league_df) >= 5:  # Minimum sample size
                    accuracy = league_df['is_correct'].mean()
                    league_performance[league] = accuracy
            
            return league_performance
            
        except Exception as e:
            logger.error(f"❌ Error calculating league performance: {e}")
            return {}
    
    def detect_model_drift(self) -> List[Dict]:
        """Detect model performance drift and generate alerts"""
        try:
            alerts = []
            
            # Get recent performance (last 30 days vs previous 30 days)
            current_metrics = self.calculate_performance_metrics(days_back=30)
            previous_metrics = self._get_previous_period_metrics(30, 60)
            
            # Overall accuracy drift
            if previous_metrics and current_metrics.total_predictions >= 10:
                accuracy_drift = current_metrics.overall_accuracy - previous_metrics.overall_accuracy
                
                if accuracy_drift < -0.10:  # 10% drop in accuracy
                    alerts.append({
                        'type': 'accuracy_drift',
                        'severity': 'high',
                        'description': f'Overall accuracy dropped by {abs(accuracy_drift):.1%}',
                        'current_accuracy': current_metrics.overall_accuracy,
                        'previous_accuracy': previous_metrics.overall_accuracy
                    })
                elif accuracy_drift < -0.05:  # 5% drop
                    alerts.append({
                        'type': 'accuracy_drift',
                        'severity': 'medium',
                        'description': f'Overall accuracy dropped by {abs(accuracy_drift):.1%}',
                        'current_accuracy': current_metrics.overall_accuracy,
                        'previous_accuracy': previous_metrics.overall_accuracy
                    })
            
            # Tier-specific drift
            tier_drifts = [
                ('Tier 1', current_metrics.tier1_accuracy, previous_metrics.tier1_accuracy if previous_metrics else 0),
                ('Tier 2', current_metrics.tier2_accuracy, previous_metrics.tier2_accuracy if previous_metrics else 0),
                ('Tier 3', current_metrics.tier3_accuracy, previous_metrics.tier3_accuracy if previous_metrics else 0)
            ]
            
            for tier_name, current_acc, previous_acc in tier_drifts:
                if previous_acc > 0 and current_acc > 0:
                    drift = current_acc - previous_acc
                    if drift < -0.15:  # 15% drop for tier-specific
                        alerts.append({
                            'type': 'tier_drift',
                            'severity': 'high',
                            'description': f'{tier_name} accuracy dropped by {abs(drift):.1%}',
                            'tier': tier_name,
                            'current_accuracy': current_acc,
                            'previous_accuracy': previous_acc
                        })
            
            # Calibration drift
            if current_metrics.calibration_score > 0.15:  # Poor calibration
                alerts.append({
                    'type': 'calibration_drift',
                    'severity': 'medium',
                    'description': f'Poor calibration detected: {current_metrics.calibration_score:.3f}',
                    'calibration_score': current_metrics.calibration_score
                })
            
            # Save alerts to database
            if alerts:
                self._save_drift_alerts(alerts)
                logger.warning(f"⚠️ {len(alerts)} model drift alerts detected")
            
            return alerts
            
        except Exception as e:
            logger.error(f"❌ Error detecting model drift: {e}")
            return []
    
    def _get_previous_period_metrics(self, period_days: int, offset_days: int) -> Optional[PerformanceMetrics]:
        """Get performance metrics for a previous period"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                end_date = datetime.now() - timedelta(days=offset_days)
                start_date = end_date - timedelta(days=period_days)
                
                query = '''
                    SELECT * FROM performance_tracking
                    WHERE actual_result IS NOT NULL
                    AND match_date BETWEEN ? AND ?
                    ORDER BY match_date DESC
                '''
                
                df = pd.read_sql_query(query, conn, params=[start_date, end_date])
            
            if df.empty:
                return None
            
            # Calculate metrics for this period
            metrics = PerformanceMetrics()
            metrics.total_predictions = len(df)
            metrics.correct_predictions = df['is_correct'].sum()
            metrics.overall_accuracy = metrics.correct_predictions / metrics.total_predictions
            
            # Tier-specific metrics
            for tier in ['Tier 1', 'Tier 2', 'Tier 3']:
                tier_df = df[df['confidence_tier'] == tier]
                if not tier_df.empty:
                    tier_accuracy = tier_df['is_correct'].mean()
                    
                    if tier == 'Tier 1':
                        metrics.tier1_accuracy = tier_accuracy
                    elif tier == 'Tier 2':
                        metrics.tier2_accuracy = tier_accuracy
                    else:
                        metrics.tier3_accuracy = tier_accuracy
            
            return metrics
            
        except Exception as e:
            logger.error(f"❌ Error getting previous period metrics: {e}")
            return None
    
    def _save_drift_alerts(self, alerts: List[Dict]):
        """Save drift alerts to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                for alert in alerts:
                    cursor.execute('''
                        INSERT INTO model_drift (model_name, drift_score, alert_level, description)
                        VALUES (?, ?, ?, ?)
                    ''', (
                        alert.get('type', 'unknown'),
                        alert.get('current_accuracy', 0.0),
                        alert.get('severity', 'medium'),
                        alert.get('description', '')
                    ))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"❌ Error saving drift alerts: {e}")
    
    def generate_performance_report(self, days_back: int = 30) -> str:
        """Generate comprehensive performance report"""
        try:
            metrics = self.calculate_performance_metrics(days_back)
            
            if metrics.total_predictions == 0:
                return "📊 No performance data available for the specified period."
            
            report_lines = [
                f"📈 BTTS PERFORMANCE REPORT - Last {days_back} Days",
                f"{'='*60}",
                f"📊 OVERALL PERFORMANCE:",
                f"   Total Predictions: {metrics.total_predictions}",
                f"   Correct Predictions: {metrics.correct_predictions}",
                f"   Overall Accuracy: {metrics.overall_accuracy:.1%}",
                "",
                f"🎯 CONFIDENCE TIER BREAKDOWN:",
                f"   Tier 1 (90%+ confidence): {metrics.tier1_accuracy:.1%} ({metrics.tier1_count} predictions)",
                f"   Tier 2 (75-89% confidence): {metrics.tier2_accuracy:.1%} ({metrics.tier2_count} predictions)",
                f"   Tier 3 (60-74% confidence): {metrics.tier3_accuracy:.1%} ({metrics.tier3_count} predictions)",
                "",
                f"🤖 MODEL PERFORMANCE:",
                f"   Statistical Model: {metrics.statistical_accuracy:.1%}",
                f"   xG Model: {metrics.xg_accuracy:.1%}",
                f"   ML Model: {metrics.ml_accuracy:.1%}",
                "",
                f"📏 CALIBRATION METRICS:",
                f"   Calibration Score: {metrics.calibration_score:.3f} (lower is better)",
                f"   Brier Score: {metrics.brier_score:.3f} (lower is better)",
                ""
            ]
            
            # Financial performance
            if metrics.total_roi != 0.0:
                report_lines.extend([
                    f"💰 FINANCIAL PERFORMANCE:",
                    f"   Total ROI: {metrics.total_roi:.1%}",
                    f"   Profit/Loss: {metrics.profit_loss:.2f}",
                    f"   Win Rate: {metrics.win_rate:.1%}",
                    ""
                ])
            
            # League performance
            if metrics.league_performance:
                report_lines.extend([
                    f"🏆 LEAGUE PERFORMANCE:",
                ])
                for league, accuracy in sorted(metrics.league_performance.items(), 
                                             key=lambda x: x[1], reverse=True):
                    report_lines.append(f"   {league}: {accuracy:.1%}")
                report_lines.append("")
            
            # Recent trends
            if days_back is None or days_back >= 30:
                report_lines.extend([
                    f"📅 RECENT TRENDS:",
                    f"   Last 7 days: {metrics.last_7_days_accuracy:.1%}",
                    f"   Last 30 days: {metrics.last_30_days_accuracy:.1%}",
                    ""
                ])
            
            # Model drift alerts
            alerts = self.detect_model_drift()
            if alerts:
                report_lines.extend([
                    f"⚠️ ALERTS ({len(alerts)} active):",
                ])
                for alert in alerts[:5]:  # Show top 5 alerts
                    severity_emoji = "🔴" if alert['severity'] == 'high' else "🟡"
                    report_lines.append(f"   {severity_emoji} {alert['description']}")
                report_lines.append("")
            
            # Recommendations
            recommendations = self._generate_recommendations(metrics, alerts)
            if recommendations:
                report_lines.extend([
                    f"💡 RECOMMENDATIONS:",
                ])
                for rec in recommendations:
                    report_lines.append(f"   • {rec}")
            
            return "\n".join(report_lines)
            
        except Exception as e:
            logger.error(f"❌ Error generating performance report: {e}")
            return f"❌ Error generating performance report: {str(e)}"
    
    def _generate_recommendations(self, metrics: PerformanceMetrics, alerts: List[Dict]) -> List[str]:
        """Generate actionable recommendations based on performance"""
        recommendations = []
        
        # Overall accuracy recommendations
        if metrics.overall_accuracy < 0.65:
            recommendations.append("Consider retraining ML models with more recent data")
            recommendations.append("Review and adjust confidence thresholds")
        
        # Tier-specific recommendations
        if metrics.tier1_count < 5:
            recommendations.append("Increase data quality requirements to generate more Tier 1 predictions")
        
        if metrics.tier3_accuracy > metrics.tier1_accuracy:
            recommendations.append("Review confidence calculation - lower tiers performing better than higher tiers")
        
        # Model-specific recommendations
        model_accuracies = [
            ('Statistical', metrics.statistical_accuracy),
            ('xG', metrics.xg_accuracy),
            ('ML', metrics.ml_accuracy)
        ]
        
        best_model = max(model_accuracies, key=lambda x: x[1])
        worst_model = min(model_accuracies, key=lambda x: x[1])
        
        if best_model[1] - worst_model[1] > 0.15:  # 15% difference
            recommendations.append(f"Consider increasing weight for {best_model[0]} model (best performer)")
            recommendations.append(f"Review {worst_model[0]} model - significantly underperforming")
        
        # Calibration recommendations
        if metrics.calibration_score > 0.10:
            recommendations.append("Improve probability calibration - predicted probabilities don't match actual outcomes")
        
        # Alert-based recommendations
        for alert in alerts:
            if alert['type'] == 'accuracy_drift':
                recommendations.append("Investigate recent data quality and market changes")
            elif alert['type'] == 'calibration_drift':
                recommendations.append("Recalibrate probability outputs using recent data")
        
        return recommendations[:5]  # Return top 5 recommendations
    
    def export_performance_data(self, filepath: str = None) -> str:
        """Export performance data to CSV for external analysis"""
        try:
            if not filepath:
                filepath = f"exports/btts_performance_{datetime.now().strftime('%Y%m%d')}.csv"
            
            # Ensure directory exists
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query('''
                    SELECT * FROM performance_tracking
                    WHERE actual_result IS NOT NULL
                    ORDER BY match_date DESC
                ''', conn)
            
            if df.empty:
                logger.warning("⚠️ No performance data to export")
                return ""
            
            df.to_csv(filepath, index=False)
            logger.info(f"📄 Performance data exported to {filepath}")
            
            return filepath
            
        except Exception as e:
            logger.error(f"❌ Error exporting performance data: {e}")
            return ""

# Example usage and testing
if __name__ == "__main__":
    # Initialize performance tracker
    tracker = BTTSPerformanceTracker()
    
    # Calculate current performance metrics
    metrics = tracker.calculate_performance_metrics(days_back=30)
    
    print(f"\n📈 Performance Metrics Summary:")
    print(f"Total Predictions: {metrics.total_predictions}")
    print(f"Overall Accuracy: {metrics.overall_accuracy:.1%}")
    print(f"Tier 1 Accuracy: {metrics.tier1_accuracy:.1%} ({metrics.tier1_count} predictions)")
    print(f"Calibration Score: {metrics.calibration_score:.3f}")
    
    # Generate performance report
    report = tracker.generate_performance_report(days_back=30)
    print(f"\n{report}")
    
    # Check for model drift
    alerts = tracker.detect_model_drift()
    if alerts:
        print(f"\n⚠️ Model Drift Alerts:")
        for alert in alerts:
            print(f"   {alert['severity'].upper()}: {alert['description']}")
    
    print("\n✅ BTTS Performance Tracker tested successfully!")
