"""
Database Manager - Handle data storage and retrieval
"""
import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
import json
from datetime import datetime, timedelta
import os
from pymongo import MongoClient
import pyarrow as pa
import pyarrow.parquet as pq

class DatabaseManager:
    """Unified database manager supporting SQLite, MongoDB, and Parquet"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.db_type = config.DATABASE_TYPE.lower()
        
        # Initialize database connection
        self.connection = None
        self.mongo_client = None
        self.mongo_db = None
        
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database connection based on configuration"""
        
        try:
            if self.db_type == 'sqlite':
                self._initialize_sqlite()
            elif self.db_type == 'mongodb':
                self._initialize_mongodb()
            elif self.db_type == 'parquet':
                self._initialize_parquet()
            else:
                raise ValueError(f"Unsupported database type: {self.db_type}")
                
            self.logger.info(f"Database initialized: {self.db_type}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {e}")
            # Fallback to SQLite
            self.db_type = 'sqlite'
            self._initialize_sqlite()
    
    def _initialize_sqlite(self):
        """Initialize SQLite database"""
        
        # Resolve database path relative to project root when not absolute
        db_path = self.config.DATABASE_PATH
        if not os.path.isabs(db_path):
            # core/database.py -> project root is the parent of 'core'
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
            db_path = os.path.join(repo_root, db_path)
        # Create directory if it doesn't exist
        db_dir = os.path.dirname(db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
        self.connection = sqlite3.connect(db_path, check_same_thread=False)
        self.connection.execute("PRAGMA foreign_keys = ON")
        try:
            self.logger.info(f"SQLite database path: {db_path}")
        except Exception:
            pass
        
        # Create tables
        self._create_sqlite_tables()
    
    def _initialize_mongodb(self):
        """Initialize MongoDB connection"""
        
        self.mongo_client = MongoClient(self.config.MONGODB_URI)
        self.mongo_db = self.mongo_client['football_predictions']
        
        # Test connection
        self.mongo_client.admin.command('ping')
    
    def _initialize_parquet(self):
        """Initialize Parquet file storage"""
        
        # Create directory structure
        self.parquet_dir = os.path.dirname(self.config.DATABASE_PATH)
        if not os.path.exists(self.parquet_dir):
            os.makedirs(self.parquet_dir)
        
        # Create subdirectories
        for subdir in ['matches', 'odds', 'predictions', 'performance']:
            path = os.path.join(self.parquet_dir, subdir)
            if not os.path.exists(path):
                os.makedirs(path)
    
    def _create_sqlite_tables(self):
        """Create SQLite tables"""
        
        tables = {
            'matches': '''
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    league TEXT NOT NULL,
                    match_date DATETIME NOT NULL,
                    home_score INTEGER,
                    away_score INTEGER,
                    status TEXT DEFAULT 'scheduled',
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''',
            
            'odds': '''
                CREATE TABLE IF NOT EXISTS odds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    bookmaker TEXT DEFAULT 'sportybet',
                    home_win_odds REAL,
                    draw_odds REAL,
                    away_win_odds REAL,
                    over_2_5_odds REAL,
                    under_2_5_odds REAL,
                    btts_yes_odds REAL,
                    btts_no_odds REAL,
                    scraped_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (match_id) REFERENCES matches (match_id)
                )
            ''',
            
            'predictions': '''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT NOT NULL,
                    home_team TEXT,
                    away_team TEXT,
                    prediction_type TEXT NOT NULL,
                    prediction_value TEXT NOT NULL,
                    probability REAL NOT NULL,
                    confidence REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (match_id) REFERENCES matches (match_id)
                )
            ''',
            
            'betting_slips': '''
                CREATE TABLE IF NOT EXISTS betting_slips (
                    slip_id TEXT PRIMARY KEY,
                    slip_type TEXT NOT NULL,
                    total_odds REAL NOT NULL,
                    total_stake REAL NOT NULL,
                    potential_return REAL NOT NULL,
                    win_probability REAL NOT NULL,
                    expected_value REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    status TEXT DEFAULT 'pending',
                    result TEXT,
                    actual_return REAL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    settled_at DATETIME
                )
            ''',
            
            'bet_selections': '''
                CREATE TABLE IF NOT EXISTS bet_selections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slip_id TEXT NOT NULL,
                    match_id TEXT NOT NULL,
                    bet_type TEXT NOT NULL,
                    selection TEXT NOT NULL,
                    odds REAL NOT NULL,
                    probability REAL NOT NULL,
                    result TEXT,
                    FOREIGN KEY (slip_id) REFERENCES betting_slips (slip_id),
                    FOREIGN KEY (match_id) REFERENCES matches (match_id)
                )
            ''',
            
            'performance': '''
                CREATE TABLE IF NOT EXISTS performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date DATE NOT NULL,
                    bet_type TEXT NOT NULL,
                    total_bets INTEGER DEFAULT 0,
                    winning_bets INTEGER DEFAULT 0,
                    total_staked REAL DEFAULT 0,
                    total_returns REAL DEFAULT 0,
                    roi REAL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            '''
        }
        
        for table_name, create_sql in tables.items():
            try:
                self.connection.execute(create_sql)
                self.connection.commit()
            except Exception as e:
                self.logger.error(f"Error creating table {table_name}: {e}")

        # Ensure backward-compatible schema updates (add missing columns)
        try:
            self._ensure_sqlite_columns(
                'predictions',
                {
                    'home_team': 'TEXT',
                    'away_team': 'TEXT'
                }
            )
        except Exception as e:
            self.logger.error(f"Error ensuring SQLite schema: {e}")

    def _ensure_sqlite_columns(self, table: str, columns: dict):
        """Ensure columns exist on a SQLite table, adding them if missing.

        Params:
            table: table name
            columns: mapping of column_name -> SQL type (e.g., 'TEXT', 'REAL')
        """
        try:
            cur = self.connection.execute(f"PRAGMA table_info({table})")
            existing = {row[1] for row in cur.fetchall()}  # row[1] is column name
            for col, col_type in columns.items():
                if col not in existing:
                    self.logger.info(f"Altering table {table}: adding missing column {col} {col_type}")
                    self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
            self.connection.commit()
        except Exception as e:
            self.logger.error(f"Failed to ensure columns on {table}: {e}")
    
    # Match data methods
    def save_matches(self, matches_df: pd.DataFrame) -> bool:
        """Save match data to database"""
        
        try:
            if self.db_type == 'sqlite':
                return self._save_matches_sqlite(matches_df)
            elif self.db_type == 'mongodb':
                return self._save_matches_mongodb(matches_df)
            elif self.db_type == 'parquet':
                return self._save_matches_parquet(matches_df)
                
        except Exception as e:
            self.logger.error(f"Error saving matches: {e}")
            return False
    
    def _save_matches_sqlite(self, matches_df: pd.DataFrame) -> bool:
        """Save matches to SQLite"""
        
        try:
            # Prepare data
            matches_df['created_at'] = datetime.now()
            matches_df['updated_at'] = datetime.now()
            
            # Insert or replace
            matches_df.to_sql('matches', self.connection, if_exists='append', 
                            index=False, method='multi')
            
            self.logger.info(f"Saved {len(matches_df)} matches to SQLite")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving matches to SQLite: {e}")
            return False
    
    def _save_matches_mongodb(self, matches_df: pd.DataFrame) -> bool:
        """Save matches to MongoDB"""
        
        try:
            collection = self.mongo_db['matches']
            
            # Convert DataFrame to records
            records = matches_df.to_dict('records')
            
            # Add timestamps
            for record in records:
                record['created_at'] = datetime.now()
                record['updated_at'] = datetime.now()
            
            # Upsert records
            for record in records:
                collection.update_one(
                    {'match_id': record['match_id']},
                    {'$set': record},
                    upsert=True
                )
            
            self.logger.info(f"Saved {len(records)} matches to MongoDB")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving matches to MongoDB: {e}")
            return False
    
    def _save_matches_parquet(self, matches_df: pd.DataFrame) -> bool:
        """Save matches to Parquet files"""
        
        try:
            # Add timestamps
            matches_df['created_at'] = datetime.now()
            matches_df['updated_at'] = datetime.now()
            
            # Save by date for efficient querying
            for date, group in matches_df.groupby(matches_df['date'].dt.date):
                filename = f"matches_{date.strftime('%Y%m%d')}.parquet"
                filepath = os.path.join(self.parquet_dir, 'matches', filename)
                
                # Merge with existing data if file exists
                if os.path.exists(filepath):
                    existing_df = pd.read_parquet(filepath)
                    combined_df = pd.concat([existing_df, group]).drop_duplicates(
                        subset=['match_id'], keep='last'
                    )
                    combined_df.to_parquet(filepath, index=False)
                else:
                    group.to_parquet(filepath, index=False)
            
            self.logger.info(f"Saved {len(matches_df)} matches to Parquet")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving matches to Parquet: {e}")
            return False
    
    def get_matches(self, start_date: datetime = None, end_date: datetime = None,
                   league: str = None) -> pd.DataFrame:
        """Retrieve matches from database"""
        
        try:
            if self.db_type == 'sqlite':
                return self._get_matches_sqlite(start_date, end_date, league)
            elif self.db_type == 'mongodb':
                return self._get_matches_mongodb(start_date, end_date, league)
            elif self.db_type == 'parquet':
                return self._get_matches_parquet(start_date, end_date, league)
                
        except Exception as e:
            self.logger.error(f"Error retrieving matches: {e}")
            return pd.DataFrame()
    
    def _get_matches_sqlite(self, start_date: datetime, end_date: datetime, 
                           league: str) -> pd.DataFrame:
        """Get matches from SQLite"""
        
        query = "SELECT * FROM matches WHERE 1=1"
        params = []
        
        if start_date:
            query += " AND match_date >= ?"
            params.append(start_date)
        
        if end_date:
            query += " AND match_date <= ?"
            params.append(end_date)
        
        if league:
            query += " AND league = ?"
            params.append(league)
        
        query += " ORDER BY match_date"
        
        return pd.read_sql_query(query, self.connection, params=params)
    
    # Odds data methods
    def save_odds(self, odds_data: List) -> bool:
        """Save odds data to database"""
        
        try:
            # Convert to DataFrame (accept dicts or objects)
            def _get(obj, name, default=None):
                try:
                    return getattr(obj, name)
                except Exception:
                    try:
                        return obj.get(name, default)
                    except Exception:
                        return default

            odds_records = []
            for odds in odds_data:
                scraped_at = _get(odds, 'scraped_at')
                if scraped_at is None:
                    scraped_at = datetime.now()
                match_id_val = _get(odds, 'match_id')
                match_id_str = str(match_id_val) if match_id_val is not None else None
                record = {
                    'match_id': match_id_str,
                    'home_win_odds': _get(odds, 'home_win_odds'),
                    'draw_odds': _get(odds, 'draw_odds'),
                    'away_win_odds': _get(odds, 'away_win_odds'),
                    'over_2_5_odds': _get(odds, 'over_2_5_odds'),
                    'under_2_5_odds': _get(odds, 'under_2_5_odds'),
                    'btts_yes_odds': _get(odds, 'btts_yes_odds'),
                    'btts_no_odds': _get(odds, 'btts_no_odds'),
                    'scraped_at': scraped_at
                }
                odds_records.append(record)
            
            odds_df = pd.DataFrame(odds_records)
            
            if self.db_type == 'sqlite':
                odds_df.to_sql('odds', self.connection, if_exists='append', 
                              index=False, method='multi')
            elif self.db_type == 'mongodb':
                collection = self.mongo_db['odds']
                collection.insert_many(odds_records)
            elif self.db_type == 'parquet':
                filename = f"odds_{datetime.now().strftime('%Y%m%d')}.parquet"
                filepath = os.path.join(self.parquet_dir, 'odds', filename)
                
                if os.path.exists(filepath):
                    existing_df = pd.read_parquet(filepath)
                    combined_df = pd.concat([existing_df, odds_df])
                    combined_df.to_parquet(filepath, index=False)
                else:
                    odds_df.to_parquet(filepath, index=False)
            
            self.logger.info(f"Saved {len(odds_records)} odds records")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving odds: {e}")
            return False
    
    # Predictions methods
    def save_predictions(self, match_id: str, predictions: Dict) -> bool:
        """Save predictions to database"""
        
        try:
            # FK guard: ensure match exists before inserting predictions (SQLite)
            if self.db_type == 'sqlite':
                try:
                    cur = self.connection.execute(
                        "SELECT 1 FROM matches WHERE match_id = ? LIMIT 1",
                        (match_id,)
                    )
                    if cur.fetchone() is None:
                        self.logger.error(f"Skipping saving predictions: match_id '{match_id}' not found in matches table (FK).")
                        return False
                except Exception as e:
                    self.logger.error(f"Error validating match_id '{match_id}': {e}")
                    return False

            # Try to fetch team names for convenience storage with predictions
            home_team_val = None
            away_team_val = None
            try:
                if self.db_type == 'sqlite':
                    cur_info = self.connection.execute(
                        "SELECT home_team, away_team FROM matches WHERE match_id = ? LIMIT 1",
                        (match_id,)
                    )
                    row = cur_info.fetchone()
                    if row is not None:
                        home_team_val, away_team_val = row[0], row[1]
            except Exception as e:
                self.logger.warning(f"Could not fetch team names for match_id {match_id}: {e}")
            
            prediction_records = []
            
            for pred_type, pred_data in predictions.items():
                if isinstance(pred_data, dict):
                    if 'prediction' in pred_data:
                        # Compute scalar probability if absent, using prob_1 for binary targets
                        prob_value = pred_data.get('probability', None)
                        if prob_value is None and 'prob_1' in pred_data:
                            try:
                                p1 = float(pred_data['prob_1'])
                                pred_label = pred_data['prediction']
                                if isinstance(pred_label, (int, float)):
                                    prob_value = p1 if int(pred_label) == 1 else (1.0 - p1)
                                elif isinstance(pred_label, bool):
                                    prob_value = p1 if pred_label else (1.0 - p1)
                            except Exception:
                                prob_value = None
                        if prob_value is None:
                            prob_value = pred_data.get('probability', 0.5)
                        record = {
                            'match_id': match_id,
                            'home_team': home_team_val,
                            'away_team': away_team_val,
                            'prediction_type': pred_type,
                            'prediction_value': str(pred_data['prediction']),
                            'probability': prob_value,
                            'confidence': pred_data.get('confidence', 0.5),
                            'model_name': pred_data.get('model', 'unknown'),
                            'created_at': datetime.now()
                        }
                        prediction_records.append(record)
            
            if not prediction_records:
                return True
            
            if self.db_type == 'sqlite':
                pred_df = pd.DataFrame(prediction_records)
                pred_df.to_sql('predictions', self.connection, if_exists='append', 
                              index=False, method='multi')
            elif self.db_type == 'mongodb':
                collection = self.mongo_db['predictions']
                collection.insert_many(prediction_records)
            elif self.db_type == 'parquet':
                pred_df = pd.DataFrame(prediction_records)
                filename = f"predictions_{datetime.now().strftime('%Y%m%d')}.parquet"
                filepath = os.path.join(self.parquet_dir, 'predictions', filename)
                
                if os.path.exists(filepath):
                    existing_df = pd.read_parquet(filepath)
                    combined_df = pd.concat([existing_df, pred_df])
                    combined_df.to_parquet(filepath, index=False)
                else:
                    pred_df.to_parquet(filepath, index=False)
            
            self.logger.info(f"Saved {len(prediction_records)} predictions for match {match_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving predictions: {e}")
            return False
    
    # Betting slip methods
    def save_betting_slip(self, betting_slip) -> bool:
        """Save betting slip to database"""
        
        try:
            if self.db_type == 'sqlite':
                return self._save_betting_slip_sqlite(betting_slip)
            elif self.db_type == 'mongodb':
                return self._save_betting_slip_mongodb(betting_slip)
            elif self.db_type == 'parquet':
                return self._save_betting_slip_parquet(betting_slip)
                
        except Exception as e:
            self.logger.error(f"Error saving betting slip: {e}")
            return False
    
    def _save_betting_slip_sqlite(self, betting_slip) -> bool:
        """Save betting slip to SQLite"""
        
        try:
            # Save main slip
            slip_data = {
                'slip_id': betting_slip.slip_id,
                'slip_type': betting_slip.slip_type,
                'total_odds': betting_slip.total_odds,
                'total_stake': betting_slip.total_stake,
                'potential_return': betting_slip.potential_return,
                'win_probability': betting_slip.win_probability,
                'expected_value': betting_slip.expected_value,
                'risk_score': betting_slip.risk_score,
                'created_at': betting_slip.created_at
            }
            
            slip_df = pd.DataFrame([slip_data])
            slip_df.to_sql('betting_slips', self.connection, if_exists='append', 
                          index=False, method='multi')
            
            # Save selections
            selection_records = []
            for bet in betting_slip.bets:
                selection = {
                    'slip_id': betting_slip.slip_id,
                    'match_id': bet.match_id,
                    'bet_type': bet.bet_type,
                    'selection': bet.selection,
                    'odds': bet.bookmaker_odds,
                    'probability': bet.predicted_probability
                }
                selection_records.append(selection)
            
            if selection_records:
                selections_df = pd.DataFrame(selection_records)
                selections_df.to_sql('bet_selections', self.connection, 
                                   if_exists='append', index=False, method='multi')
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving betting slip to SQLite: {e}")
            return False
    
    # Performance tracking methods
    def update_performance(self, date: datetime, bet_type: str, 
                          total_bets: int, winning_bets: int,
                          total_staked: float, total_returns: float) -> bool:
        """Update performance statistics"""
        
        try:
            roi = ((total_returns - total_staked) / total_staked * 100) if total_staked > 0 else 0
            
            performance_data = {
                'date': date.date(),
                'bet_type': bet_type,
                'total_bets': total_bets,
                'winning_bets': winning_bets,
                'total_staked': total_staked,
                'total_returns': total_returns,
                'roi': roi,
                'created_at': datetime.now()
            }
            
            if self.db_type == 'sqlite':
                perf_df = pd.DataFrame([performance_data])
                perf_df.to_sql('performance', self.connection, if_exists='append', 
                              index=False, method='multi')
            elif self.db_type == 'mongodb':
                collection = self.mongo_db['performance']
                collection.insert_one(performance_data)
            elif self.db_type == 'parquet':
                perf_df = pd.DataFrame([performance_data])
                filename = f"performance_{date.strftime('%Y%m')}.parquet"
                filepath = os.path.join(self.parquet_dir, 'performance', filename)
                
                if os.path.exists(filepath):
                    existing_df = pd.read_parquet(filepath)
                    combined_df = pd.concat([existing_df, perf_df])
                    combined_df.to_parquet(filepath, index=False)
                else:
                    perf_df.to_parquet(filepath, index=False)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error updating performance: {e}")
            return False
    
    def get_performance_stats(self, days: int = 30) -> Dict[str, Any]:
        """Get performance statistics for the last N days"""
        
        try:
            start_date = datetime.now() - timedelta(days=days)
            
            if self.db_type == 'sqlite':
                query = """
                    SELECT bet_type, 
                           SUM(total_bets) as total_bets,
                           SUM(winning_bets) as winning_bets,
                           SUM(total_staked) as total_staked,
                           SUM(total_returns) as total_returns,
                           AVG(roi) as avg_roi
                    FROM performance 
                    WHERE date >= ? 
                    GROUP BY bet_type
                """
                
                df = pd.read_sql_query(query, self.connection, params=[start_date.date()])
                
                if df.empty:
                    return {}
                
                # Calculate overall stats
                total_bets = df['total_bets'].sum()
                winning_bets = df['winning_bets'].sum()
                total_staked = df['total_staked'].sum()
                total_returns = df['total_returns'].sum()
                
                stats = {
                    'total_bets': int(total_bets),
                    'winning_bets': int(winning_bets),
                    'win_rate': winning_bets / total_bets if total_bets > 0 else 0,
                    'total_staked': float(total_staked),
                    'total_returns': float(total_returns),
                    'net_profit': float(total_returns - total_staked),
                    'roi': ((total_returns - total_staked) / total_staked) if total_staked > 0 else 0,
                    'by_bet_type': {}
                }
                
                # Stats by bet type
                for _, row in df.iterrows():
                    bet_type = row['bet_type']
                    stats['by_bet_type'][bet_type] = {
                        'count': int(row['total_bets']),
                        'win_rate': row['winning_bets'] / row['total_bets'] if row['total_bets'] > 0 else 0,
                        'roi': row['avg_roi'] / 100,
                        'profit': float(row['total_returns'] - row['total_staked'])
                    }
                
                return stats
                
        except Exception as e:
            self.logger.error(f"Error getting performance stats: {e}")
            return {}
    
    def close(self):
        """Close database connections"""
        
        try:
            if self.connection:
                self.connection.close()
            
            if self.mongo_client:
                self.mongo_client.close()
                
            self.logger.info("Database connections closed")
            
        except Exception as e:
            self.logger.error(f"Error closing database connections: {e}")
    
    def __del__(self):
        """Destructor to ensure connections are closed"""
        self.close()
