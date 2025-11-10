"""
Machine Learning Models for Football Prediction
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Tuple, Optional, Any
import logging
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class FootballPredictor:
    """Advanced ML predictor for football matches"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.target_encoders = {}
        
        # Model configurations
        self.model_configs = {
            'xgboost': {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            },
            'random_forest': {
                'n_estimators': 150,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42
            },
            'logistic_regression': {
                'C': 1.0,
                'max_iter': 1000,
                'random_state': 42
            },
            'neural_network': {
                'hidden_layer_sizes': (100, 50),
                'max_iter': 500,
                'random_state': 42
            },
            'lightgbm': {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            }
        }
    
    def prepare_features(self, matches_df: pd.DataFrame, team_stats: Dict) -> pd.DataFrame:
        """Prepare comprehensive features for ML models"""
        self.logger.info("Preparing features for ML models")
        
        # Defensive copy with clean, unique, monotonic index to avoid reindex errors later
        features_df = matches_df.copy().reset_index(drop=True)
        
        # Add team statistics features
        features_df = self._add_team_stats_features(features_df, team_stats)
        
        # Add form features
        features_df = self._add_form_features(features_df)
        
        # Add head-to-head features
        features_df = self._add_h2h_features(features_df)
        
        # Add match context features
        features_df = self._add_context_features(features_df)
        
        # Add goal-based features
        features_df = self._add_goal_features(features_df)
        
        # Add time-based features
        features_df = self._add_time_features(features_df)
        
        self.logger.info(f"Prepared {len(features_df.columns)} features")
        return features_df
    
    def _add_team_stats_features(self, df: pd.DataFrame, team_stats: Dict) -> pd.DataFrame:
        """Add team statistics features"""
        
        def get_team_stat(team_name, stat_name, default=0):
            """Helper function to safely get team stats"""
            team_stat = team_stats.get(team_name)
            if team_stat is None:
                return default
            return getattr(team_stat, stat_name, default)
        
        # Home team stats
        df['home_wins'] = df['home_team'].map(lambda x: get_team_stat(x, 'wins', 0))
        df['home_draws'] = df['home_team'].map(lambda x: get_team_stat(x, 'draws', 0))
        df['home_losses'] = df['home_team'].map(lambda x: get_team_stat(x, 'losses', 0))
        df['home_goals_for'] = df['home_team'].map(lambda x: get_team_stat(x, 'goals_for', 0))
        df['home_goals_against'] = df['home_team'].map(lambda x: get_team_stat(x, 'goals_against', 0))
        df['home_avg_goals_scored'] = df['home_team'].map(lambda x: get_team_stat(x, 'avg_goals_scored', 0.0))
        df['home_avg_goals_conceded'] = df['home_team'].map(lambda x: get_team_stat(x, 'avg_goals_conceded', 0.0))
        df['home_clean_sheets'] = df['home_team'].map(lambda x: get_team_stat(x, 'clean_sheets', 0))
        df['home_btts_percentage'] = df['home_team'].map(lambda x: get_team_stat(x, 'btts_percentage', 0.0))
        
        # Away team stats
        df['away_wins'] = df['away_team'].map(lambda x: get_team_stat(x, 'wins', 0))
        df['away_draws'] = df['away_team'].map(lambda x: get_team_stat(x, 'draws', 0))
        df['away_losses'] = df['away_team'].map(lambda x: get_team_stat(x, 'losses', 0))
        df['away_goals_for'] = df['away_team'].map(lambda x: get_team_stat(x, 'goals_for', 0))
        df['away_goals_against'] = df['away_team'].map(lambda x: get_team_stat(x, 'goals_against', 0))
        df['away_avg_goals_scored'] = df['away_team'].map(lambda x: get_team_stat(x, 'avg_goals_scored', 0.0))
        df['away_avg_goals_conceded'] = df['away_team'].map(lambda x: get_team_stat(x, 'avg_goals_conceded', 0.0))
        df['away_clean_sheets'] = df['away_team'].map(lambda x: get_team_stat(x, 'clean_sheets', 0))
        df['away_btts_percentage'] = df['away_team'].map(lambda x: get_team_stat(x, 'btts_percentage', 0.0))
        
        # Derived features
        df['home_win_rate'] = df['home_wins'] / (df['home_wins'] + df['home_draws'] + df['home_losses'] + 1)
        df['away_win_rate'] = df['away_wins'] / (df['away_wins'] + df['away_draws'] + df['away_losses'] + 1)
        df['home_goal_difference'] = df['home_goals_for'] - df['home_goals_against']
        df['away_goal_difference'] = df['away_goals_for'] - df['away_goals_against']
        
        # Team strength comparison
        df['attack_strength_diff'] = df['home_avg_goals_scored'] - df['away_avg_goals_conceded']
        df['defense_strength_diff'] = df['away_avg_goals_scored'] - df['home_avg_goals_conceded']
        df['overall_strength_diff'] = df['home_win_rate'] - df['away_win_rate']
        
        return df
    
    def _add_form_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add recent form features"""
        
        # Determine correct date column
        date_col = 'match_date' if 'match_date' in df.columns else ('date' if 'date' in df.columns else None)
        
        # Calculate form points (3 for win, 1 for draw, 0 for loss)
        def calculate_form_points(team_name, matches_df, n_matches=5):
            team_matches = matches_df[
                (matches_df['home_team'] == team_name) | (matches_df['away_team'] == team_name)
            ]
            if date_col:
                # Robust sort by parsed datetime
                sort_dt = pd.to_datetime(team_matches[date_col], errors='coerce')
                team_matches = team_matches.assign(_sort_dt=sort_dt).sort_values('_sort_dt', ascending=False).drop(columns=['_sort_dt'])
            team_matches = team_matches.head(n_matches)
            
            points = 0
            for _, match in team_matches.iterrows():
                if pd.isna(match['home_score']) or pd.isna(match['away_score']):
                    continue
                    
                if match['home_team'] == team_name:
                    if match['home_score'] > match['away_score']:
                        points += 3
                    elif match['home_score'] == match['away_score']:
                        points += 1
                else:
                    if match['away_score'] > match['home_score']:
                        points += 3
                    elif match['away_score'] == match['home_score']:
                        points += 1
            
            return points
        
        df['home_form_5'] = df['home_team'].apply(lambda x: calculate_form_points(x, df, 5))
        df['away_form_5'] = df['away_team'].apply(lambda x: calculate_form_points(x, df, 5))
        df['home_form_10'] = df['home_team'].apply(lambda x: calculate_form_points(x, df, 10))
        df['away_form_10'] = df['away_team'].apply(lambda x: calculate_form_points(x, df, 10))
        
        df['form_difference_5'] = df['home_form_5'] - df['away_form_5']
        df['form_difference_10'] = df['home_form_10'] - df['away_form_10']
        
        return df
    
    def _add_h2h_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add head-to-head features"""
        
        # Determine correct date column
        date_col = 'match_date' if 'match_date' in df.columns else ('date' if 'date' in df.columns else None)
        
        def get_h2h_stats(home_team, away_team, matches_df, n_matches=10):
            h2h = matches_df[
                ((matches_df['home_team'] == home_team) & (matches_df['away_team'] == away_team)) |
                ((matches_df['home_team'] == away_team) & (matches_df['away_team'] == home_team))
            ]
            if date_col:
                sort_dt = pd.to_datetime(h2h[date_col], errors='coerce')
                h2h = h2h.assign(_sort_dt=sort_dt).sort_values('_sort_dt', ascending=False).drop(columns=['_sort_dt'])
            h2h = h2h.head(n_matches)
            
            if len(h2h) == 0:
                return {'h2h_home_wins': 0, 'h2h_draws': 0, 'h2h_away_wins': 0, 'h2h_avg_goals': 0}
            
            home_wins = len(h2h[
                ((h2h['home_team'] == home_team) & (h2h['home_score'] > h2h['away_score'])) |
                ((h2h['away_team'] == home_team) & (h2h['away_score'] > h2h['home_score']))
            ])
            
            draws = len(h2h[h2h['home_score'] == h2h['away_score']])
            away_wins = len(h2h) - home_wins - draws
            avg_goals = (h2h['home_score'] + h2h['away_score']).mean()
            
            return {
                'h2h_home_wins': home_wins,
                'h2h_draws': draws,
                'h2h_away_wins': away_wins,
                'h2h_avg_goals': avg_goals if not pd.isna(avg_goals) else 0
            }
        
        h2h_stats = df.apply(lambda row: get_h2h_stats(row['home_team'], row['away_team'], df), axis=1)
        h2h_df = pd.DataFrame(h2h_stats.tolist())
        
        df = pd.concat([df, h2h_df], axis=1)
        
        return df
    
    def _add_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add match context features"""
        
        # League encoding
        le_league = LabelEncoder()
        df['league_encoded'] = le_league.fit_transform(df['league'])
        
        # Home advantage (historical home win rate in league)
        league_home_advantage = df.groupby('league').apply(
            lambda x: (x['home_score'] > x['away_score']).mean()
        ).to_dict()
        
        df['league_home_advantage'] = df['league'].map(league_home_advantage)
        
        return df
    
    def _add_goal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add goal-based features"""
        
        # Total goals prediction features
        df['expected_total_goals'] = df['home_avg_goals_scored'] + df['away_avg_goals_scored']
        df['expected_home_goals'] = (df['home_avg_goals_scored'] + df['away_avg_goals_conceded']) / 2
        df['expected_away_goals'] = (df['away_avg_goals_scored'] + df['home_avg_goals_conceded']) / 2
        
        # BTTS probability features
        df['btts_probability'] = (df['home_btts_percentage'] + df['away_btts_percentage']) / 200
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        
        # Determine correct date column
        date_col = 'match_date' if 'match_date' in df.columns else ('date' if 'date' in df.columns else None)
        
        if date_col:
            # Robust parsing across mixed formats; coerce invalid to NaT instead of raising
            try:
                dt_series = pd.to_datetime(df[date_col], format='mixed', errors='coerce')
            except TypeError:
                # Older pandas without format='mixed'
                dt_series = pd.to_datetime(df[date_col], errors='coerce', utc=False)
            
            if not pd.api.types.is_datetime64_any_dtype(dt_series):
                # Fallback: fill neutral values
                df['month'] = 0
                df['day_of_week'] = 0
                df['is_weekend'] = 0
                return df
            
            df['month'] = dt_series.dt.month.fillna(0).astype(int)
            df['day_of_week'] = dt_series.dt.dayofweek.fillna(0).astype(int)
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        else:
            # Fallback defaults if no date column present
            df['month'] = 0
            df['day_of_week'] = 0
            df['is_weekend'] = 0
        
        return df
    
    def create_targets(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Create target variables for different prediction tasks"""
        
        targets = {}
        
        # 1X2 Result
        def get_result(row):
            if pd.isna(row['home_score']) or pd.isna(row['away_score']):
                return None
            if row['home_score'] > row['away_score']:
                return 'H'  # Home win
            elif row['home_score'] == row['away_score']:
                return 'D'  # Draw
            else:
                return 'A'  # Away win
        
        targets['result'] = df.apply(get_result, axis=1)
        
        # Over/Under 2.5 goals
        targets['over_2_5'] = (df['home_score'] + df['away_score'] > 2.5).astype(int)
        targets['over_1_5'] = (df['home_score'] + df['away_score'] > 1.5).astype(int)
        targets['over_3_5'] = (df['home_score'] + df['away_score'] > 3.5).astype(int)
        
        # Both Teams to Score
        targets['btts'] = ((df['home_score'] > 0) & (df['away_score'] > 0)).astype(int)
        
        # Home team goals
        targets['home_goals'] = df['home_score']
        targets['away_goals'] = df['away_score']
        
        return targets
    
    def train_models(self, features_df: pd.DataFrame, targets: Dict[str, pd.Series]) -> Dict[str, Dict]:
        """Train all ML models for different prediction tasks"""
        
        self.logger.info("Training ML models")
        min_samples = getattr(self.config, 'MIN_SAMPLES_PER_TARGET', 30)
        
        # Prepare feature matrix
        exclude_cols = {'match_id', 'home_team', 'away_team', 'league', 'home_score', 'away_score', 'match_date', 'date'}
        feature_columns = [col for col in features_df.columns if col not in exclude_cols]
        X_raw = features_df[feature_columns]
        # Log any clearly non-numeric dtypes
        non_numeric_cols = [c for c in X_raw.columns if not pd.api.types.is_numeric_dtype(X_raw[c])]
        if non_numeric_cols:
            self.logger.debug(f"Non-numeric feature columns detected and will be coerced: {non_numeric_cols}")
        # Coerce to numeric and fill NaNs
        X = X_raw.apply(pd.to_numeric, errors='coerce').fillna(0)
        # Persist final feature column order
        self.feature_columns = list(X.columns)
        
        results = {}
        
        classification_targets = {'result', 'over_2_5', 'over_1_5', 'over_3_5', 'btts'}
        
        for target_name, y in targets.items():
            if y.isna().all():
                self.logger.warning(f"Skipping {target_name}: all target values are NaN (no labeled data)")
                continue
            
            self.logger.info(f"Training models for {target_name}")
            
            # Remove rows with missing targets
            mask = ~y.isna()
            X_clean = X[mask]
            y_clean = y[mask]
            
            if len(y_clean) < min_samples:  # Minimum samples required
                self.logger.warning(f"Insufficient data for {target_name}: {len(y_clean)} samples (min {min_samples})")
                continue
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_clean)
            self.scalers[target_name] = scaler
            
            # Encode target if categorical
            if target_name == 'result':
                le = LabelEncoder()
                y_encoded = le.fit_transform(y_clean)
                self.target_encoders[target_name] = le
            else:
                y_encoded = y_clean
            
            # Split data
            if target_name in classification_targets:
                # Stratify only valid for classification with >=2 classes
                if len(pd.unique(y_encoded)) >= 2:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
                    )
                else:
                    self.logger.warning(f"Skipping stratify for {target_name} due to single class")
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_scaled, y_encoded, test_size=0.2, random_state=42
                    )
            else:
                # Regression: do not stratify
                X_train, X_test, y_train, y_test = train_test_split(
                    X_scaled, y_encoded, test_size=0.2, random_state=42
                )
            
            # Train models
            target_results = {}
            
            for model_name in self.config.MODEL_TYPES:
                try:
                    model = self._create_model(model_name, target_name)
                    model.fit(X_train, y_train)
                    
                    # Evaluate
                    y_pred = model.predict(X_test)
                    if target_name in classification_targets:
                        acc = accuracy_score(y_test, y_pred)
                        # Cross-validation for classification
                        cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=5)
                        target_results[model_name] = {
                            'model': model,
                            'accuracy': acc,
                            'cv_mean': cv_scores.mean(),
                            'cv_std': cv_scores.std()
                        }
                        self.logger.info(f"{model_name} for {target_name}: Accuracy={acc:.3f}, CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}")
                    else:
                        # Regression metrics
                        from sklearn.metrics import r2_score
                        r2 = r2_score(y_test, y_pred)
                        cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=5, scoring='r2')
                        target_results[model_name] = {
                            'model': model,
                            'r2': r2,
                            'cv_mean': cv_scores.mean(),
                            'cv_std': cv_scores.std()
                        }
                        self.logger.info(f"{model_name} for {target_name}: R2={r2:.3f}, CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}")
                    
                except Exception as e:
                    self.logger.error(f"Error training {model_name} for {target_name}: {e}")
            # Select and store best model for this target
            if target_results:
                best_model_name = max(target_results.keys(), key=lambda x: target_results[x]['cv_mean'])
                target_results['best_model'] = best_model_name
                self.logger.info(f"Best model for {target_name}: {best_model_name}")

            # Persist per-target results
            results[target_name] = target_results

        # After looping all targets, set models mapping once
        self.models = results
        try:
            trained = [k for k, v in results.items() if isinstance(v, dict) and 'best_model' in v]
            self.logger.info(f"Trained targets: {trained}")
        except Exception:
            pass
        return results
    
    def _create_model(self, model_name: str, target_name: str):
        """Create a specific model instance"""
        
        # Determine if target is classification or regression
        classification_targets = {'result', 'over_2_5', 'over_1_5', 'over_3_5', 'btts'}
        is_classification = target_name in classification_targets
        
        if model_name == 'xgboost':
            if is_classification:
                return xgb.XGBClassifier(**self.model_configs['xgboost'])
            else:
                return xgb.XGBRegressor(**self.model_configs['xgboost'])
        
        elif model_name == 'random_forest':
            if is_classification:
                return RandomForestClassifier(**self.model_configs['random_forest'])
            else:
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(**self.model_configs['random_forest'])
        
        elif model_name == 'neural_network':
            if is_classification:
                return MLPClassifier(**self.model_configs['neural_network'])
            else:
                from sklearn.neural_network import MLPRegressor
                return MLPRegressor(**self.model_configs['neural_network'])
        
        elif model_name == 'lightgbm':
            if is_classification:
                return lgb.LGBMClassifier(**self.model_configs['lightgbm'])
            else:
                return lgb.LGBMRegressor(**self.model_configs['lightgbm'])
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def predict_match(self, home_team: str, away_team: str, features_df: pd.DataFrame) -> Dict[str, Any]:
        """Predict outcomes for a specific match"""
        
        # Find match in features
        match_row = features_df[
            (features_df['home_team'] == home_team) & (features_df['away_team'] == away_team)
        ]
        
        if len(match_row) == 0:
            self.logger.warning(f"No features found for {home_team} vs {away_team}")
            return {}
        
        # Work with a single row Series for safe access
        row0 = match_row.iloc[0]
        
        # Ensure numeric features only if we have trained models and feature columns defined
        match_features = None
        if self.models and self.feature_columns:
            try:
                match_features = row0[self.feature_columns]
                match_features = pd.to_numeric(match_features, errors='coerce').fillna(0)
            except Exception:
                match_features = None
        
        predictions = {}
        if not self.models:
            # Heuristic fallback: produce reasonable predictions without trained models
            try:
                # Pull commonly available engineered features with safe defaults
                # Use overall strength and home advantage to estimate 1X2
                overall_diff = float(row0.get('overall_strength_diff', 0.0))
                home_rate = float(row0.get('home_win_rate', 0.5))
                away_rate = float(row0.get('away_win_rate', 0.5))
                league_home_adv = float(row0.get('league_home_advantage', 0.45))
                exp_goals = float(row0.get('expected_total_goals', 2.4))
                btts_prob = float(row0.get('btts_probability', 0.5))

                # Simple logistic blend for home/draw/away probabilities
                # Base home edge
                home_edge = 0.25 + 0.5 * (home_rate - away_rate) + 0.3 * overall_diff + (league_home_adv - 0.5) * 0.5
                # Clamp
                home_prob = max(0.05, min(0.85, 0.5 + home_edge))
                # Symmetric away prob around rates
                away_edge = 0.25 + 0.5 * (away_rate - home_rate) - 0.3 * overall_diff - (league_home_adv - 0.5) * 0.5
                away_prob = max(0.05, min(0.85, 0.5 + away_edge))
                # Draw as residual with mild preference around 0.25
                draw_prob_raw = max(0.05, 0.25 - abs(overall_diff) * 0.1)
                # Normalize
                s = home_prob + away_prob + draw_prob_raw
                home_prob, away_prob, draw_prob = home_prob / s, away_prob / s, draw_prob_raw / s

                # Determine result pick and confidence
                probs_map = {'H': home_prob, 'D': draw_prob, 'A': away_prob}
                best_label = max(probs_map, key=probs_map.get)
                confidence = float(max(probs_map.values()))

                predictions['result'] = {
                    'probabilities': {'H': home_prob, 'D': draw_prob, 'A': away_prob},
                    'prediction': best_label,
                    'confidence': confidence
                }

                # Over/Under heuristics around expected goals
                predictions['over_2_5'] = {
                    'prob_1': float(max(0.05, min(0.95, (exp_goals - 2.5) * 0.5 + 0.5))),
                    'prediction': int(exp_goals > 2.5)
                }
                predictions['over_1_5'] = {
                    'prob_1': float(max(0.1, min(0.98, (exp_goals - 1.5) * 0.5 + 0.7))),
                    'prediction': int(exp_goals > 1.5)
                }
                predictions['over_3_5'] = {
                    'prob_1': float(max(0.02, min(0.9, (exp_goals - 3.5) * 0.5 + 0.3))),
                    'prediction': int(exp_goals > 3.5)
                }
                # BTTS heuristic from engineered probability
                predictions['btts'] = {
                    'prob_1': float(max(0.05, min(0.95, btts_prob))),
                    'prediction': int(btts_prob >= 0.5)
                }
            except Exception as e:
                self.logger.warning(f"Heuristic prediction failed: {e}")
        else:
            try:
                self.logger.debug(f"Available targets for prediction: {list(self.models.keys())}")
            except Exception:
                pass
        
        classification_targets = {'result', 'over_2_5', 'over_1_5', 'over_3_5', 'btts'}
        
        for target_name, target_models in self.models.items():
            if 'best_model' not in target_models:
                continue
            
            best_model_name = target_models['best_model']
            model = target_models[best_model_name]['model']
            
            # Scale features
            scaler = self.scalers[target_name]
            if match_features is None:
                # Build from available feature columns, filling 0 when missing
                missing_safe = pd.Series({c: float(row0.get(c, 0.0)) for c in self.feature_columns})
                features_scaled = scaler.transform([pd.to_numeric(missing_safe, errors='coerce').fillna(0).values])
            else:
                features_scaled = scaler.transform([match_features.values])
            
            # Make prediction
            if target_name == 'result':
                probabilities = model.predict_proba(features_scaled)[0]
                le = self.target_encoders[target_name]
                
                predictions[target_name] = {
                    'probabilities': {
                        le.classes_[i]: prob for i, prob in enumerate(probabilities)
                    },
                    'prediction': le.inverse_transform([model.predict(features_scaled)[0]])[0],
                    'confidence': max(probabilities)
                }
            elif target_name in classification_targets:
                # Binary classification targets
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(features_scaled)[0]
                    # Assumes positive class is encoded as 1 (sklearn compliant)
                    positive_prob = probs[1] if len(probs) > 1 else probs[0]
                else:
                    positive_prob = 0.0
                pred_value = model.predict(features_scaled)[0]
                predictions[target_name] = {
                    'prob_1': float(positive_prob),
                    'prediction': int(pred_value)
                }
            else:
                pred_value = model.predict(features_scaled)[0]
                
                if hasattr(model, 'predict_proba'):
                    confidence = max(model.predict_proba(features_scaled)[0])
                else:
                    confidence = 0.8  # Default confidence for regression
                
                predictions[target_name] = {
                    'prediction': pred_value,
                    'confidence': confidence
                }
        
        return predictions
    
    def save_models(self, filepath: str):
        """Save trained models to disk"""
        
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_columns': self.feature_columns,
            'target_encoders': self.target_encoders,
            'config': self.model_configs
        }
        
        joblib.dump(model_data, filepath)
        self.logger.info(f"Models saved to {filepath}")
    
    def load_models(self, filepath: str):
        """Load trained models from disk"""
        
        if not os.path.exists(filepath):
            self.logger.warning(f"Model file not found: {filepath}")
            return False
        
        try:
            model_data = joblib.load(filepath)
            
            self.models = model_data['models']
            self.scalers = model_data['scalers']
            self.feature_columns = model_data['feature_columns']
            self.target_encoders = model_data['target_encoders']
            
            self.logger.info(f"Models loaded from {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
            return False
    
    def get_feature_importance(self, target_name: str) -> Dict[str, float]:
        """Get feature importance for a specific target"""
        
        if target_name not in self.models or 'best_model' not in self.models[target_name]:
            return {}
        
        best_model_name = self.models[target_name]['best_model']
        model = self.models[target_name][best_model_name]['model']
        
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(self.feature_columns, model.feature_importances_))
            # Sort by importance
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        return {}
    
    def evaluate_model_performance(self) -> Dict[str, Dict]:
        """Evaluate performance of all trained models"""
        
        performance = {}
        
        for target_name, target_models in self.models.items():
            if 'best_model' not in target_models:
                continue
            
            target_performance = {}
            
            for model_name, model_data in target_models.items():
                if model_name == 'best_model':
                    continue
                
                target_performance[model_name] = {
                    'accuracy': model_data['accuracy'],
                    'cv_mean': model_data['cv_mean'],
                    'cv_std': model_data['cv_std']
                }
            
            performance[target_name] = target_performance
        
        return performance
