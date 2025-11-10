"""
BTTS Machine Learning Model
Implements the 25% weighted ML component with XGBoost ensemble
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
import pickle
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from btts_config import config

# Configure logging
logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

@dataclass
class MLFeatures:
    """Container for ML model features"""
    # Team strength features (8)
    home_goals_scored_avg: float = 0.0
    home_goals_conceded_avg: float = 0.0
    away_goals_scored_avg: float = 0.0
    away_goals_conceded_avg: float = 0.0
    home_xg_avg: float = 0.0
    home_xga_avg: float = 0.0
    away_xg_avg: float = 0.0
    away_xga_avg: float = 0.0
    
    # Form indicators (8)
    home_btts_rate_l6: float = 0.0
    home_btts_rate_l10: float = 0.0
    home_btts_rate_l20: float = 0.0
    away_btts_rate_l6: float = 0.0
    away_btts_rate_l10: float = 0.0
    away_btts_rate_l20: float = 0.0
    home_form_trend: float = 0.0
    away_form_trend: float = 0.0
    
    # Venue-specific (6)
    home_goals_scored_home: float = 0.0
    home_goals_conceded_home: float = 0.0
    away_goals_scored_away: float = 0.0
    away_goals_conceded_away: float = 0.0
    home_btts_rate_home: float = 0.0
    away_btts_rate_away: float = 0.0
    
    # League context (4)
    league_btts_avg: float = 0.0
    league_goals_avg: float = 0.0
    season_phase: float = 0.0  # 0-1 (early to late season)
    matchday: int = 0
    
    # Head-to-head (2)
    h2h_btts_rate: float = 0.0
    h2h_goals_avg: float = 0.0
    
    # Match context (2)
    match_importance: float = 0.0  # 0-1 scale
    weather_impact: float = 0.0    # -0.15 to +0.05
    
    def to_array(self) -> np.ndarray:
        """Convert features to numpy array for ML model"""
        return np.array([
            self.home_goals_scored_avg, self.home_goals_conceded_avg,
            self.away_goals_scored_avg, self.away_goals_conceded_avg,
            self.home_xg_avg, self.home_xga_avg, self.away_xg_avg, self.away_xga_avg,
            self.home_btts_rate_l6, self.home_btts_rate_l10, self.home_btts_rate_l20,
            self.away_btts_rate_l6, self.away_btts_rate_l10, self.away_btts_rate_l20,
            self.home_form_trend, self.away_form_trend,
            self.home_goals_scored_home, self.home_goals_conceded_home,
            self.away_goals_scored_away, self.away_goals_conceded_away,
            self.home_btts_rate_home, self.away_btts_rate_away,
            self.league_btts_avg, self.league_goals_avg, self.season_phase, self.matchday,
            self.h2h_btts_rate, self.h2h_goals_avg,
            self.match_importance, self.weather_impact
        ])

class BTTSMLModel:
    """
    Machine Learning model for BTTS predictions
    Implements the 25% weighted component of the ensemble
    """
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.is_trained = False
        self.model_performance = {}
        
        # Feature names for interpretability
        self.feature_names = [
            'home_goals_scored_avg', 'home_goals_conceded_avg',
            'away_goals_scored_avg', 'away_goals_conceded_avg',
            'home_xg_avg', 'home_xga_avg', 'away_xg_avg', 'away_xga_avg',
            'home_btts_rate_l6', 'home_btts_rate_l10', 'home_btts_rate_l20',
            'away_btts_rate_l6', 'away_btts_rate_l10', 'away_btts_rate_l20',
            'home_form_trend', 'away_form_trend',
            'home_goals_scored_home', 'home_goals_conceded_home',
            'away_goals_scored_away', 'away_goals_conceded_away',
            'home_btts_rate_home', 'away_btts_rate_away',
            'league_btts_avg', 'league_goals_avg', 'season_phase', 'matchday',
            'h2h_btts_rate', 'h2h_goals_avg',
            'match_importance', 'weather_impact'
        ]
    
    def prepare_training_data(self, matches_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from historical matches
        
        Args:
            matches_df: DataFrame with historical match data and features
            
        Returns:
            Tuple of (X, y) for training
        """
        try:
            logger.info(f"📊 Preparing training data from {len(matches_df)} matches")
            
            # Extract features
            X = []
            y = []
            
            for _, match in matches_df.iterrows():
                # Create features object
                features = MLFeatures()
                
                # Populate features from match data
                for feature_name in self.feature_names:
                    if feature_name in match:
                        setattr(features, feature_name, match[feature_name])
                
                # Convert to array
                feature_array = features.to_array()
                
                # Handle missing values
                feature_array = np.nan_to_num(feature_array, nan=0.0)
                
                X.append(feature_array)
                
                # Target variable (BTTS = 1 if both teams scored, 0 otherwise)
                btts = 1 if (match['home_goals'] > 0 and match['away_goals'] > 0) else 0
                y.append(btts)
            
            X = np.array(X)
            y = np.array(y)
            
            logger.info(f"✅ Prepared {len(X)} training samples with {X.shape[1]} features")
            logger.info(f"📈 BTTS rate in training data: {y.mean():.1%}")
            
            return X, y
            
        except Exception as e:
            logger.error(f"❌ Error preparing training data: {e}")
            return np.array([]), np.array([])
    
    def train_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train ensemble of ML models
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Dictionary with model performance metrics
        """
        try:
            logger.info("🚀 Starting ML model training...")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
                stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers['main'] = scaler
            
            # Train XGBoost (primary model)
            logger.info("🌟 Training XGBoost model...")
            xgb_model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=6,
                learning_rate=0.1,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=config.RANDOM_STATE,
                eval_metric='logloss'
            )
            
            xgb_model.fit(X_train, y_train)
            self.models['xgboost'] = xgb_model
            
            # Train Random Forest (secondary model)
            logger.info("🌲 Training Random Forest model...")
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=config.RANDOM_STATE
            )
            
            rf_model.fit(X_train, y_train)
            self.models['random_forest'] = rf_model
            
            # Train Logistic Regression (tertiary model)
            logger.info("📊 Training Logistic Regression model...")
            lr_model = LogisticRegression(
                random_state=config.RANDOM_STATE,
                max_iter=1000
            )
            
            lr_model.fit(X_train_scaled, y_train)
            self.models['logistic_regression'] = lr_model
            
            # Evaluate models
            performance = {}
            for model_name, model in self.models.items():
                if model_name == 'logistic_regression':
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                accuracy = accuracy_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                performance[model_name] = {
                    'accuracy': accuracy,
                    'auc': auc
                }
                
                logger.info(f"✅ {model_name}: Accuracy={accuracy:.3f}, AUC={auc:.3f}")
            
            # Cross-validation for XGBoost
            cv_scores = cross_val_score(xgb_model, X_train, y_train, 
                                      cv=config.CV_FOLDS, scoring='accuracy')
            logger.info(f"🔄 XGBoost CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
            
            # Feature importance
            self.feature_importance = dict(zip(self.feature_names, xgb_model.feature_importances_))
            
            # Log top features
            top_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            logger.info("🔝 Top 10 most important features:")
            for feature, importance in top_features:
                logger.info(f"   {feature}: {importance:.3f}")
            
            self.model_performance = performance
            self.is_trained = True
            
            logger.info("🎉 ML model training completed successfully!")
            return performance
            
        except Exception as e:
            logger.error(f"❌ Error training ML models: {e}")
            return {}
    
    def predict_btts_ml(self, features: MLFeatures) -> Dict:
        """
        Generate BTTS prediction using ML ensemble
        
        Args:
            features: MLFeatures object with match features
            
        Returns:
            Dictionary with ML prediction details
        """
        try:
            if not self.is_trained:
                logger.warning("⚠️ ML models not trained yet")
                return {
                    'model': 'ml',
                    'probability': 0.5,
                    'confidence': 0.0,
                    'error': 'Models not trained'
                }
            
            # Convert features to array
            feature_array = features.to_array().reshape(1, -1)
            feature_array = np.nan_to_num(feature_array, nan=0.0)
            
            # Get predictions from all models
            predictions = {}
            
            # XGBoost prediction
            if 'xgboost' in self.models:
                xgb_prob = self.models['xgboost'].predict_proba(feature_array)[0, 1]
                predictions['xgboost'] = xgb_prob
            
            # Random Forest prediction
            if 'random_forest' in self.models:
                rf_prob = self.models['random_forest'].predict_proba(feature_array)[0, 1]
                predictions['random_forest'] = rf_prob
            
            # Logistic Regression prediction
            if 'logistic_regression' in self.models:
                feature_array_scaled = self.scalers['main'].transform(feature_array)
                lr_prob = self.models['logistic_regression'].predict_proba(feature_array_scaled)[0, 1]
                predictions['logistic_regression'] = lr_prob
            
            # Ensemble prediction (weighted average)
            weights = {'xgboost': 0.5, 'random_forest': 0.3, 'logistic_regression': 0.2}
            ensemble_prob = sum(predictions[model] * weights[model] 
                              for model in predictions if model in weights)
            
            # Calculate confidence based on model agreement
            confidence = self._calculate_ml_confidence(predictions, ensemble_prob)
            
            # Feature contribution analysis
            feature_contributions = self._analyze_feature_contributions(features)
            
            # Generate reasoning
            reasoning = self._generate_ml_reasoning(predictions, feature_contributions)
            
            prediction = {
                'model': 'ml',
                'probability': ensemble_prob,
                'confidence': confidence,
                'individual_predictions': predictions,
                'feature_contributions': feature_contributions,
                'reasoning': reasoning,
                'recommendation': 'YES' if ensemble_prob > 0.65 else 'NO'
            }
            
            logger.info(f"🤖 ML prediction: {ensemble_prob:.1%} (confidence: {confidence:.1%})")
            
            return prediction
            
        except Exception as e:
            logger.error(f"❌ Error in ML prediction: {e}")
            return {
                'model': 'ml',
                'probability': 0.5,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _calculate_ml_confidence(self, predictions: Dict[str, float], 
                                ensemble_prob: float) -> float:
        """Calculate confidence based on model agreement"""
        if len(predictions) < 2:
            return 0.6
        
        # Calculate standard deviation of predictions
        pred_values = list(predictions.values())
        pred_std = np.std(pred_values)
        
        # Base confidence
        base_confidence = 0.7
        
        # Agreement bonus (lower std = higher agreement = higher confidence)
        if pred_std < 0.05:  # Very high agreement
            base_confidence += 0.15
        elif pred_std < 0.10:  # High agreement
            base_confidence += 0.10
        elif pred_std < 0.15:  # Moderate agreement
            base_confidence += 0.05
        else:  # Low agreement
            base_confidence -= 0.10
        
        # Extreme probability penalty (models less confident at extremes)
        if ensemble_prob < 0.2 or ensemble_prob > 0.8:
            base_confidence += 0.05  # Actually more confident at extremes
        
        return min(0.95, max(0.3, base_confidence))
    
    def _analyze_feature_contributions(self, features: MLFeatures) -> Dict[str, float]:
        """Analyze which features contribute most to the prediction"""
        if 'xgboost' not in self.models:
            return {}
        
        feature_array = features.to_array()
        contributions = {}
        
        # Use feature importance as proxy for contribution
        for i, feature_name in enumerate(self.feature_names):
            importance = self.feature_importance.get(feature_name, 0.0)
            feature_value = feature_array[i]
            
            # Normalize contribution
            contribution = importance * abs(feature_value)
            contributions[feature_name] = contribution
        
        # Return top 5 contributors
        top_contributors = dict(sorted(contributions.items(), 
                                     key=lambda x: x[1], reverse=True)[:5])
        
        return top_contributors
    
    def _generate_ml_reasoning(self, predictions: Dict[str, float],
                              feature_contributions: Dict[str, float]) -> str:
        """Generate human-readable reasoning for ML prediction"""
        reasoning_parts = []
        
        # Model agreement analysis
        pred_values = list(predictions.values())
        avg_pred = np.mean(pred_values)
        std_pred = np.std(pred_values)
        
        if std_pred < 0.05:
            reasoning_parts.append("🤝 High model agreement supports prediction")
        elif std_pred < 0.15:
            reasoning_parts.append("✅ Moderate model agreement")
        else:
            reasoning_parts.append("⚠️ Mixed signals from different models")
        
        # Individual model insights
        if 'xgboost' in predictions:
            xgb_pred = predictions['xgboost']
            if xgb_pred > 0.75:
                reasoning_parts.append("🌟 XGBoost strongly favors BTTS")
            elif xgb_pred < 0.25:
                reasoning_parts.append("🌟 XGBoost strongly against BTTS")
        
        # Feature contribution insights
        if feature_contributions:
            top_feature = max(feature_contributions.items(), key=lambda x: x[1])
            feature_name = top_feature[0].replace('_', ' ').title()
            reasoning_parts.append(f"🔍 Key factor: {feature_name}")
        
        # Prediction strength
        if avg_pred > 0.8:
            reasoning_parts.append("💪 Strong ML signal for BTTS")
        elif avg_pred < 0.2:
            reasoning_parts.append("💪 Strong ML signal against BTTS")
        else:
            reasoning_parts.append("📊 Moderate ML prediction")
        
        return " | ".join(reasoning_parts)
    
    def save_models(self, filepath: str = None):
        """Save trained models to disk"""
        if not filepath:
            filepath = config.ML_MODEL_PATH
        
        try:
            model_data = {
                'models': self.models,
                'scalers': self.scalers,
                'feature_importance': self.feature_importance,
                'feature_names': self.feature_names,
                'model_performance': self.model_performance,
                'is_trained': self.is_trained,
                'training_date': datetime.now()
            }
            
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info(f"💾 ML models saved to {filepath}")
            
        except Exception as e:
            logger.error(f"❌ Error saving models: {e}")
    
    def load_models(self, filepath: str = None):
        """Load trained models from disk"""
        if not filepath:
            filepath = config.ML_MODEL_PATH
        
        try:
            if not os.path.exists(filepath):
                logger.warning(f"⚠️ Model file not found: {filepath}")
                return False
            
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.models = model_data['models']
            self.scalers = model_data['scalers']
            self.feature_importance = model_data['feature_importance']
            self.feature_names = model_data['feature_names']
            self.model_performance = model_data['model_performance']
            self.is_trained = model_data['is_trained']
            
            logger.info(f"📂 ML models loaded from {filepath}")
            logger.info(f"🗓️ Training date: {model_data.get('training_date', 'Unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")
            return False

# Example usage and testing
if __name__ == "__main__":
    # Initialize the ML model
    model = BTTSMLModel()
    
    # Create sample training data
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = []
    for i in range(n_samples):
        # Generate realistic feature values
        home_goals_avg = np.random.normal(1.5, 0.5)
        away_goals_avg = np.random.normal(1.3, 0.5)
        home_btts_rate = np.random.beta(2, 2)  # Beta distribution for rates
        away_btts_rate = np.random.beta(2, 2)
        
        # Simulate BTTS outcome based on features
        btts_prob = (home_goals_avg * away_goals_avg * home_btts_rate * away_btts_rate) / 4
        btts = 1 if np.random.random() < btts_prob else 0
        
        sample_data.append({
            'home_goals_scored_avg': max(0, home_goals_avg),
            'away_goals_scored_avg': max(0, away_goals_avg),
            'home_btts_rate_l10': home_btts_rate,
            'away_btts_rate_l10': away_btts_rate,
            'league_btts_avg': 0.6,
            'home_goals': 2 if btts else np.random.choice([0, 1, 2]),
            'away_goals': 1 if btts else np.random.choice([0, 1])
        })
    
    # Convert to DataFrame
    training_df = pd.DataFrame(sample_data)
    
    # Fill missing features with defaults
    for feature_name in model.feature_names:
        if feature_name not in training_df.columns:
            training_df[feature_name] = 0.0
    
    # Prepare and train
    X, y = model.prepare_training_data(training_df)
    if len(X) > 0:
        performance = model.train_models(X, y)
        print(f"\n🎯 Model Performance:")
        for model_name, metrics in performance.items():
            print(f"{model_name}: Accuracy={metrics['accuracy']:.3f}, AUC={metrics['auc']:.3f}")
    
    # Test prediction
    test_features = MLFeatures()
    test_features.home_goals_scored_avg = 1.8
    test_features.away_goals_scored_avg = 1.5
    test_features.home_btts_rate_l10 = 0.7
    test_features.away_btts_rate_l10 = 0.6
    test_features.league_btts_avg = 0.6
    
    prediction = model.predict_btts_ml(test_features)
    print(f"\n🤖 Test Prediction: {prediction['probability']:.1%}")
    print(f"Reasoning: {prediction['reasoning']}")
    
    print("\n✅ BTTS ML Model initialized and tested successfully!")
