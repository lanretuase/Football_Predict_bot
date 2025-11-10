"""
Double Chance Prediction System for 1X Bets
Generates predictions for Home Win or Draw (1X) with odds 1.20-1.30
One match per league to reach 50 matches total
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from core.data_collector import FootballDataCollector
from core.ml_models import MLModelManager
from core.betting_engine import BettingEngine, BetRecommendation
from config import config
import sqlite3
import json

@dataclass
class DoubleChanceMatch:
    """Double chance match prediction"""
    match_id: str
    home_team: str
    away_team: str
    league: str
    match_date: datetime
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    double_chance_1x_prob: float  # Home Win OR Draw
    predicted_1x_odds: float
    confidence: float
    value_score: float

class DoubleChancePredictor:
    """Specialized predictor for 1X double chance bets"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.data_collector = FootballDataCollector(config)
        self.ml_manager = MLModelManager()
        self.betting_engine = BettingEngine()
        
        # Target parameters for 1X double chance
        self.target_odds_min = 1.20
        self.target_odds_max = 1.30
        self.min_confidence = 0.65
        self.target_matches = 50
        
        # Extended league list to reach 50 matches
        self.extended_leagues = [
            # Top European Leagues
            'Premier League', 'La Liga', 'Serie A', 'Bundesliga', 'Ligue 1',
            'Eredivisie', 'Primeira Liga', 'Belgian Pro League', 'Swiss Super League',
            'Austrian Bundesliga', 'Scottish Premiership', 'Danish Superliga',
            'Norwegian Eliteserien', 'Swedish Allsvenskan', 'Finnish Veikkausliiga',
            
            # Major International Competitions
            'UEFA Champions League', 'UEFA Europa League', 'UEFA Conference League',
            
            # South American Leagues
            'Brazilian Serie A', 'Argentine Primera', 'Colombian Primera A',
            'Chilean Primera', 'Uruguayan Primera', 'Peruvian Primera',
            
            # North American Leagues
            'MLS', 'Liga MX', 'Canadian Premier League',
            
            # Asian Leagues
            'J1 League', 'K League 1', 'Chinese Super League', 'A-League',
            'Thai League 1', 'Malaysian Super League',
            
            # African Leagues
            'Egyptian Premier League', 'South African Premier League',
            'Moroccan Botola', 'Tunisian Ligue Professionnelle 1',
            
            # Additional European Leagues
            'Turkish Super Lig', 'Russian Premier League', 'Ukrainian Premier League',
            'Czech First League', 'Polish Ekstraklasa', 'Hungarian NB I',
            'Croatian HNL', 'Serbian SuperLiga', 'Bulgarian First League',
            'Romanian Liga 1', 'Greek Super League', 'Cypriot First Division'
        ]
    
    def calculate_double_chance_probability(self, home_prob: float, draw_prob: float, away_prob: float) -> Dict[str, float]:
        """Calculate double chance probabilities from 1X2 probabilities"""
        # Normalize probabilities to ensure they sum to 1
        total = home_prob + draw_prob + away_prob
        if total > 0:
            home_prob /= total
            draw_prob /= total
            away_prob /= total
        
        return {
            '1X': home_prob + draw_prob,  # Home Win OR Draw
            '12': home_prob + away_prob,  # Home Win OR Away Win
            'X2': draw_prob + away_prob   # Draw OR Away Win
        }
    
    def predict_match_probabilities(self, match_data: Dict) -> Optional[Dict[str, float]]:
        """Predict 1X2 probabilities for a match using ML models"""
        try:
            # Prepare features for ML prediction
            features_df = self._prepare_match_features(match_data)
            
            if features_df is None or len(features_df) == 0:
                return None
            
            # Get prediction from ML models
            prediction_result = self.ml_manager.predict_match(
                match_data['home_team'],
                match_data['away_team'], 
                features_df
            )
            
            if hasattr(prediction_result, 'probabilities'):
                probs = prediction_result.probabilities
                return {
                    'home': probs.get('H', probs.get('1', 0.33)),
                    'draw': probs.get('D', probs.get('X', 0.33)),
                    'away': probs.get('A', probs.get('2', 0.33))
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error predicting match probabilities: {e}")
            return None
    
    def _prepare_match_features(self, match_data: Dict) -> Optional[pd.DataFrame]:
        """Prepare features for ML prediction"""
        try:
            # Create basic features DataFrame
            features = {
                'home_team': match_data['home_team'],
                'away_team': match_data['away_team'],
                'league': match_data.get('league', 'Unknown'),
                'match_date': match_data.get('match_date', datetime.now()),
                # Add more features as needed
            }
            
            return pd.DataFrame([features])
            
        except Exception as e:
            self.logger.error(f"Error preparing match features: {e}")
            return None
    
    def get_upcoming_matches(self) -> List[Dict]:
        """Get upcoming matches from all leagues"""
        try:
            # Connect to database
            conn = sqlite3.connect(config.DATABASE_PATH)
            
            # Get upcoming matches from next 7 days
            end_date = datetime.now() + timedelta(days=7)
            
            query = """
            SELECT DISTINCT 
                id as match_id,
                home_team,
                away_team,
                league,
                match_date,
                season
            FROM matches 
            WHERE match_date BETWEEN datetime('now') AND datetime('now', '+7 days')
            AND home_team IS NOT NULL 
            AND away_team IS NOT NULL
            ORDER BY match_date ASC
            """
            
            matches_df = pd.read_sql_query(query, conn)
            conn.close()
            
            if matches_df.empty:
                self.logger.warning("No upcoming matches found in database")
                return []
            
            # Convert to list of dictionaries
            matches = matches_df.to_dict('records')
            
            # Convert match_date strings to datetime objects
            for match in matches:
                if isinstance(match['match_date'], str):
                    try:
                        match['match_date'] = datetime.fromisoformat(match['match_date'].replace('Z', '+00:00'))
                    except:
                        match['match_date'] = datetime.now()
            
            self.logger.info(f"Found {len(matches)} upcoming matches")
            return matches
            
        except Exception as e:
            self.logger.error(f"Error getting upcoming matches: {e}")
            return []
    
    def filter_matches_by_league(self, matches: List[Dict]) -> List[Dict]:
        """Select one match per league, prioritizing leagues with better data"""
        league_matches = {}
        
        # Group matches by league
        for match in matches:
            league = match.get('league', 'Unknown')
            if league not in league_matches:
                league_matches[league] = []
            league_matches[league].append(match)
        
        # Select one match per league (prioritize by date)
        selected_matches = []
        for league, league_match_list in league_matches.items():
            if league in self.extended_leagues:
                # Sort by date and take the earliest
                sorted_matches = sorted(league_match_list, key=lambda x: x['match_date'])
                selected_matches.append(sorted_matches[0])
        
        # If we need more matches, add from remaining leagues
        if len(selected_matches) < self.target_matches:
            remaining_leagues = set(league_matches.keys()) - set(self.extended_leagues)
            for league in list(remaining_leagues)[:self.target_matches - len(selected_matches)]:
                sorted_matches = sorted(league_matches[league], key=lambda x: x['match_date'])
                selected_matches.append(sorted_matches[0])
        
        self.logger.info(f"Selected {len(selected_matches)} matches from different leagues")
        return selected_matches[:self.target_matches]
    
    def generate_double_chance_predictions(self) -> List[DoubleChanceMatch]:
        """Generate 1X double chance predictions for 50 matches"""
        self.logger.info("Starting double chance prediction generation...")
        
        # Get upcoming matches
        upcoming_matches = self.get_upcoming_matches()
        if not upcoming_matches:
            self.logger.error("No upcoming matches available")
            return []
        
        # Filter to one match per league
        selected_matches = self.filter_matches_by_league(upcoming_matches)
        
        predictions = []
        processed_leagues = set()
        
        for match in selected_matches:
            try:
                league = match.get('league', 'Unknown')
                
                # Skip if we already have a match from this league
                if league in processed_leagues:
                    continue
                
                # Predict match probabilities
                match_probs = self.predict_match_probabilities(match)
                
                if match_probs is None:
                    # Use fallback probabilities based on league strength
                    match_probs = self._get_fallback_probabilities(match)
                
                # Calculate double chance probabilities
                dc_probs = self.calculate_double_chance_probability(
                    match_probs['home'],
                    match_probs['draw'], 
                    match_probs['away']
                )
                
                # Calculate predicted odds for 1X
                prob_1x = dc_probs['1X']
                if prob_1x > 0:
                    predicted_odds = 1.0 / prob_1x
                else:
                    continue
                
                # Check if odds are in target range
                if self.target_odds_min <= predicted_odds <= self.target_odds_max:
                    # Calculate confidence and value
                    confidence = min(0.95, prob_1x * 1.2)  # Boost confidence slightly
                    
                    # Simple value calculation (can be enhanced with real odds)
                    market_odds = predicted_odds * 0.95  # Assume 5% bookmaker margin
                    value_score = (predicted_odds - market_odds) / market_odds
                    
                    if confidence >= self.min_confidence:
                        prediction = DoubleChanceMatch(
                            match_id=str(match['match_id']),
                            home_team=match['home_team'],
                            away_team=match['away_team'],
                            league=league,
                            match_date=match['match_date'],
                            home_win_prob=match_probs['home'],
                            draw_prob=match_probs['draw'],
                            away_win_prob=match_probs['away'],
                            double_chance_1x_prob=prob_1x,
                            predicted_1x_odds=predicted_odds,
                            confidence=confidence,
                            value_score=value_score
                        )
                        
                        predictions.append(prediction)
                        processed_leagues.add(league)
                        
                        if len(predictions) >= self.target_matches:
                            break
                
            except Exception as e:
                self.logger.error(f"Error processing match {match}: {e}")
                continue
        
        self.logger.info(f"Generated {len(predictions)} double chance predictions")
        return predictions
    
    def _get_fallback_probabilities(self, match: Dict) -> Dict[str, float]:
        """Get fallback probabilities when ML prediction fails"""
        league = match.get('league', 'Unknown')
        
        # League-based probability adjustments
        if 'Premier League' in league or 'La Liga' in league or 'Serie A' in league:
            # Top leagues - more balanced
            return {'home': 0.45, 'draw': 0.30, 'away': 0.25}
        elif 'Champions League' in league or 'Europa League' in league:
            # European competitions - slightly favor home
            return {'home': 0.42, 'draw': 0.28, 'away': 0.30}
        else:
            # Other leagues - standard home advantage
            return {'home': 0.48, 'draw': 0.27, 'away': 0.25}
    
    def save_predictions_to_file(self, predictions: List[DoubleChanceMatch], filename: str = None):
        """Save predictions to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"exports/double_chance_1x_predictions_{timestamp}.json"
        
        # Convert predictions to serializable format
        predictions_data = []
        for pred in predictions:
            pred_dict = {
                'match_id': pred.match_id,
                'home_team': pred.home_team,
                'away_team': pred.away_team,
                'league': pred.league,
                'match_date': pred.match_date.isoformat(),
                'home_win_prob': round(pred.home_win_prob, 4),
                'draw_prob': round(pred.draw_prob, 4),
                'away_win_prob': round(pred.away_win_prob, 4),
                'double_chance_1x_prob': round(pred.double_chance_1x_prob, 4),
                'predicted_1x_odds': round(pred.predicted_1x_odds, 2),
                'confidence': round(pred.confidence, 4),
                'value_score': round(pred.value_score, 4),
                'bet_recommendation': '1X (Home Win or Draw)',
                'target_odds_range': f"{self.target_odds_min}-{self.target_odds_max}"
            }
            predictions_data.append(pred_dict)
        
        # Save to file
        import os
        os.makedirs('exports', exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                'generated_at': datetime.now().isoformat(),
                'total_predictions': len(predictions_data),
                'bet_type': '1X Double Chance',
                'odds_range': f"{self.target_odds_min}-{self.target_odds_max}",
                'predictions': predictions_data
            }, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Saved {len(predictions_data)} predictions to {filename}")
        return filename
    
    def print_predictions_summary(self, predictions: List[DoubleChanceMatch]):
        """Print a summary of predictions"""
        if not predictions:
            print("No predictions generated.")
            return
        
        print(f"\n{'='*80}")
        print(f"DOUBLE CHANCE 1X PREDICTIONS SUMMARY")
        print(f"{'='*80}")
        print(f"Total Predictions: {len(predictions)}")
        print(f"Bet Type: 1X (Home Win or Draw)")
        print(f"Target Odds Range: {self.target_odds_min} - {self.target_odds_max}")
        print(f"Minimum Confidence: {self.min_confidence}")
        print(f"{'='*80}")
        
        # Group by league for display
        league_groups = {}
        for pred in predictions:
            if pred.league not in league_groups:
                league_groups[pred.league] = []
            league_groups[pred.league].append(pred)
        
        for league, league_preds in sorted(league_groups.items()):
            print(f"\n{league}:")
            print("-" * 60)
            
            for pred in league_preds:
                match_date_str = pred.match_date.strftime("%Y-%m-%d %H:%M")
                print(f"{pred.home_team} vs {pred.away_team}")
                print(f"  Date: {match_date_str}")
                print(f"  1X Probability: {pred.double_chance_1x_prob:.1%}")
                print(f"  Predicted Odds: {pred.predicted_1x_odds:.2f}")
                print(f"  Confidence: {pred.confidence:.1%}")
                print(f"  Value Score: {pred.value_score:.3f}")
                print()

def main():
    """Main function to generate double chance predictions"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create predictor and generate predictions
    predictor = DoubleChancePredictor()
    
    print("Generating Double Chance 1X Predictions...")
    print("Target: 50 matches, one from each league")
    print("Odds Range: 1.20 - 1.30")
    print("Bet Type: 1X (Home Win or Draw)")
    print("-" * 50)
    
    # Generate predictions
    predictions = predictor.generate_double_chance_predictions()
    
    if predictions:
        # Print summary
        predictor.print_predictions_summary(predictions)
        
        # Save to file
        filename = predictor.save_predictions_to_file(predictions)
        print(f"\nPredictions saved to: {filename}")
        
        # Calculate summary statistics
        avg_odds = np.mean([p.predicted_1x_odds for p in predictions])
        avg_confidence = np.mean([p.confidence for p in predictions])
        avg_1x_prob = np.mean([p.double_chance_1x_prob for p in predictions])
        
        print(f"\nSUMMARY STATISTICS:")
        print(f"Average 1X Odds: {avg_odds:.2f}")
        print(f"Average Confidence: {avg_confidence:.1%}")
        print(f"Average 1X Probability: {avg_1x_prob:.1%}")
        print(f"Leagues Covered: {len(set(p.league for p in predictions))}")
        
    else:
        print("No suitable predictions found. Try adjusting parameters.")

if __name__ == "__main__":
    main()
