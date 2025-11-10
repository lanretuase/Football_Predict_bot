"""
Betting Engine - Smart betting slip generation and value bet detection
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from itertools import combinations
import time
import logging
from datetime import datetime
import uuid
import math
from utils.team_names import names_match, load_alias_map

@dataclass
class BetRecommendation:
    """Single bet recommendation"""
    match_id: str
    home_team: str
    away_team: str
    league: str
    match_time: datetime
    bet_type: str  # '1X2', 'O/U', 'BTTS', etc.
    selection: str  # 'Home', 'Over 2.5', 'Yes', etc.
    predicted_probability: float
    bookmaker_odds: float
    implied_probability: float
    value: float  # Expected value
    confidence: float
    stake_percentage: float
    expected_return: float
    risk_level: str  # 'Low', 'Medium', 'High'

@dataclass
class BettingSlip:
    """Multiple bet combination (accumulator)"""
    slip_id: str
    bets: List[BetRecommendation]
    total_odds: float
    total_stake: float
    potential_return: float
    win_probability: float
    expected_value: float
    risk_score: float
    slip_type: str  # 'single', 'double', 'treble', 'accumulator'
    created_at: datetime

class BettingEngine:
    """Advanced betting engine with value detection and slip generation"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Risk management parameters
        self.max_stake_per_bet = config.MAX_STAKE_PER_BET
        self.bankroll_percentage = config.BANKROLL_PERCENTAGE
        self.value_threshold = config.VALUE_BET_THRESHOLD
        self.min_confidence = config.MIN_PREDICTION_CONFIDENCE
        self.max_kelly_fraction = getattr(config, 'MAX_KELLY_FRACTION', 0.05)
        self.min_stake_pct = getattr(config, 'MIN_STAKE_PCT', 0.01)
        self.max_stake_pct = getattr(config, 'MAX_STAKE_PCT', 0.05)
        # Combo thresholds (may be overridden by Safe Mode)
        self.combo_max_risk = getattr(config, 'COMBO_MAX_RISK', 0.8)
        self.combo_min_win_prob = getattr(config, 'COMBO_MIN_WIN_PROB', 0.10)
        # Max combination size used by engine (may be overridden by Safe Mode)
        self.max_combination_size = getattr(config, 'MAX_COMBINATION_SIZE', 3)
        
        # Safe Mode configuration
        self.safe_mode = getattr(config, 'SAFE_MODE', False)
        self.safe_min_leg_prob = getattr(config, 'SAFE_MIN_LEG_PROB', 0.65)
        self.safe_max_leg_odds = getattr(config, 'SAFE_MAX_LEG_ODDS', 2.50)
        self.safe_target_odds = getattr(config, 'SAFE_TARGET_ODDS', [1.5, 2.0, 3.0])
        self.safe_combo_min_win_prob = getattr(config, 'SAFE_COMBO_MIN_WIN_PROB', 0.35)
        self.safe_combo_max_risk = getattr(config, 'SAFE_COMBO_MAX_RISK', 0.6)
        self.safe_max_combination_size = getattr(config, 'SAFE_MAX_COMBINATION_SIZE', 3)
        if self.safe_mode:
            # Tighten global thresholds for combinations
            self.combo_max_risk = self.safe_combo_max_risk
            self.combo_min_win_prob = self.safe_combo_min_win_prob
            self.max_combination_size = min(self.max_combination_size, self.safe_max_combination_size)
        
        # Team name matching configuration
        self.name_strategy = getattr(config, 'NAME_MATCHING_STRATEGY', 'normalize')
        self.fuzzy_threshold = getattr(config, 'FUZZY_THRESHOLD', 0.85)
        alias_file = getattr(config, 'TEAM_ALIAS_FILE', '')
        self.alias_map = load_alias_map(alias_file) if getattr(config, 'USE_NAME_NORMALIZATION', True) else {}
        
        # Betting markets configuration
        self.markets = {
            '1X2': ['Home', 'Draw', 'Away'],
            'O/U_2.5': ['Over 2.5', 'Under 2.5'],
            'O/U_1.5': ['Over 1.5', 'Under 1.5'],
            'O/U_3.5': ['Over 3.5', 'Under 3.5'],
            'BTTS': ['Yes', 'No'],
            'Double_Chance': ['1X', '12', 'X2'],
            'Handicap': ['Home -1', 'Home +1', 'Away -1', 'Away +1']
        }
    
    def analyze_value_bets(self, predictions: Dict, odds_data: List) -> List[BetRecommendation]:
        """Identify value bets by comparing predictions with bookmaker odds"""
        
        self.logger.info("Analyzing value bets")
        value_bets = []
        
        for odds in odds_data:
            # Find corresponding predictions by matching team names robustly
            match_predictions = None
            for pred_key, pred_data in predictions.items():
                # Expect pred_key like "Home_Away"; split safely
                if '_' in pred_key:
                    p_home, p_away = pred_key.split('_', 1)
                else:
                    # Fallback: skip malformed keys
                    continue
                if names_match(p_home, odds.home_team, self.name_strategy, self.fuzzy_threshold, self.alias_map) \
                   and names_match(p_away, odds.away_team, self.name_strategy, self.fuzzy_threshold, self.alias_map):
                    match_predictions = pred_data
                    break
            
            if not match_predictions:
                continue
            
            # Analyze 1X2 market
            if odds.home_win_odds and odds.draw_odds and odds.away_win_odds:
                value_bets.extend(self._analyze_1x2_value(odds, match_predictions))
            
            # Analyze Over/Under markets
            if odds.over_2_5_odds and odds.under_2_5_odds:
                value_bets.extend(self._analyze_ou_value(odds, match_predictions, '2.5'))
            
            # Analyze BTTS market
            if odds.btts_yes_odds and odds.btts_no_odds:
                value_bets.extend(self._analyze_btts_value(odds, match_predictions))
        
        # Filter by value threshold and confidence
        # Diagnostics: counts before filtering
        try:
            total_candidates = len(value_bets)
            below_value = sum(1 for b in value_bets if b.value < self.value_threshold)
            below_conf = sum(1 for b in value_bets if b.confidence < self.min_confidence)
            self.logger.info(
                f"Value-bet candidates before filters: {total_candidates} | "
                f"below value<{self.value_threshold}: {below_value} | "
                f"below conf<{self.min_confidence}: {below_conf}"
            )
        except Exception:
            pass

        filtered_bets = [
            bet for bet in value_bets
            if bet.value >= self.value_threshold and bet.confidence >= self.min_confidence
        ]
        
        # Safe Mode: keep only high-probability, lower-odds legs
        if self.safe_mode:
            before_safe = len(filtered_bets)
            filtered_bets = [
                b for b in filtered_bets
                if (b.predicted_probability >= self.safe_min_leg_prob) and (b.bookmaker_odds <= self.safe_max_leg_odds)
            ]
            self.logger.info(
                f"SafeMode: legs {before_safe} -> {len(filtered_bets)} after prob>={self.safe_min_leg_prob}, odds<={self.safe_max_leg_odds}"
            )
            # Prefer by probability, then by value
            filtered_bets.sort(key=lambda x: (x.predicted_probability, x.value), reverse=True)
        
        # Sort by value (highest first)
        filtered_bets.sort(key=lambda x: x.value, reverse=True)
        
        self.logger.info(f"Found {len(filtered_bets)} value bets")
        return filtered_bets
    
    def _analyze_1x2_value(self, odds, predictions) -> List[BetRecommendation]:
        """Analyze value in 1X2 market"""
        value_bets = []
        
        if 'result' not in predictions:
            return value_bets
        
        result_pred = predictions['result']
        probabilities = result_pred.get('probabilities', {})
        
        # Map predictions to odds
        odds_mapping = {
            'H': odds.home_win_odds,
            'D': odds.draw_odds,
            'A': odds.away_win_odds
        }
        
        selection_names = {
            'H': 'Home',
            'D': 'Draw', 
            'A': 'Away'
        }
        
        for outcome, prob in probabilities.items():
            if outcome in odds_mapping and odds_mapping[outcome]:
                bookmaker_odds = odds_mapping[outcome]
                implied_prob = 1 / bookmaker_odds
                value = (prob * bookmaker_odds) - 1
                
                if value > 0:  # Positive expected value
                    bet = BetRecommendation(
                        match_id=odds.match_id,
                        home_team=odds.home_team,
                        away_team=odds.away_team,
                        league=odds.league,
                        match_time=odds.match_time,
                        bet_type='1X2',
                        selection=selection_names[outcome],
                        predicted_probability=prob,
                        bookmaker_odds=bookmaker_odds,
                        implied_probability=implied_prob,
                        value=value,
                        confidence=float(prob),
                        stake_percentage=self._calculate_stake_percentage(value, prob),
                        expected_return=0,  # Will be calculated later
                        risk_level=self._assess_risk_level(bookmaker_odds, prob)
                    )
                    value_bets.append(bet)
        
        return value_bets
    
    def _analyze_ou_value(self, odds, predictions, threshold: str) -> List[BetRecommendation]:
        """Analyze value in Over/Under market"""
        value_bets = []
        
        target_key = f'over_{threshold.replace(".", "_")}'
        if target_key not in predictions:
            return value_bets
        
        over_entry = predictions.get(target_key, {}) or {}
        over_prob = over_entry.get('prediction', None)
        if over_prob is None:
            return value_bets
        under_prob = 1 - over_prob
        confidence = float(over_entry.get('confidence', 0.5))
        
        # Over bet analysis
        if getattr(odds, f'over_{threshold.replace(".", "_")}_odds', None):
            over_odds = getattr(odds, f'over_{threshold.replace(".", "_")}_odds')
            implied_prob = 1 / over_odds
            value = (over_prob * over_odds) - 1
            
            if value > 0:
                bet = BetRecommendation(
                    match_id=odds.match_id,
                    home_team=odds.home_team,
                    away_team=odds.away_team,
                    league=odds.league,
                    match_time=odds.match_time,
                    bet_type=f'O/U_{threshold}',
                    selection=f'Over {threshold}',
                    predicted_probability=over_prob,
                    bookmaker_odds=over_odds,
                    implied_probability=implied_prob,
                    value=value,
                    confidence=confidence,
                    stake_percentage=self._calculate_stake_percentage(value, over_prob),
                    expected_return=0,
                    risk_level=self._assess_risk_level(over_odds, over_prob)
                )
                value_bets.append(bet)
        
        # Under bet analysis
        if getattr(odds, f'under_{threshold.replace(".", "_")}_odds', None):
            under_odds = getattr(odds, f'under_{threshold.replace(".", "_")}_odds')
            implied_prob = 1 / under_odds
            value = (under_prob * under_odds) - 1
            
            if value > 0:
                bet = BetRecommendation(
                    match_id=odds.match_id,
                    home_team=odds.home_team,
                    away_team=odds.away_team,
                    league=odds.league,
                    match_time=odds.match_time,
                    bet_type=f'O/U_{threshold}',
                    selection=f'Under {threshold}',
                    predicted_probability=under_prob,
                    bookmaker_odds=under_odds,
                    implied_probability=implied_prob,
                    value=value,
                    confidence=confidence,
                    stake_percentage=self._calculate_stake_percentage(value, under_prob),
                    expected_return=0,
                    risk_level=self._assess_risk_level(under_odds, under_prob)
                )
                value_bets.append(bet)
        
        return value_bets
    
    def _analyze_btts_value(self, odds, predictions) -> List[BetRecommendation]:
        """Analyze value in Both Teams to Score market"""
        value_bets = []
        
        if 'btts' not in predictions:
            return value_bets
        
        btts_entry = predictions.get('btts', {}) or {}
        btts_prob = btts_entry.get('prediction', None)
        if btts_prob is None:
            return value_bets
        no_btts_prob = 1 - btts_prob
        confidence = float(btts_entry.get('confidence', 0.5))
        
        # BTTS Yes analysis
        if odds.btts_yes_odds:
            implied_prob = 1 / odds.btts_yes_odds
            value = (btts_prob * odds.btts_yes_odds) - 1
            
            if value > 0:
                bet = BetRecommendation(
                    match_id=odds.match_id,
                    home_team=odds.home_team,
                    away_team=odds.away_team,
                    league=odds.league,
                    match_time=odds.match_time,
                    bet_type='BTTS',
                    selection='Yes',
                    predicted_probability=btts_prob,
                    bookmaker_odds=odds.btts_yes_odds,
                    implied_probability=implied_prob,
                    value=value,
                    confidence=confidence,
                    stake_percentage=self._calculate_stake_percentage(value, btts_prob),
                    expected_return=0,
                    risk_level=self._assess_risk_level(odds.btts_yes_odds, btts_prob)
                )
                value_bets.append(bet)
        
        # BTTS No analysis
        if odds.btts_no_odds:
            implied_prob = 1 / odds.btts_no_odds
            value = (no_btts_prob * odds.btts_no_odds) - 1
            
            if value > 0:
                bet = BetRecommendation(
                    match_id=odds.match_id,
                    home_team=odds.home_team,
                    away_team=odds.away_team,
                    league=odds.league,
                    match_time=odds.match_time,
                    bet_type='BTTS',
                    selection='No',
                    predicted_probability=no_btts_prob,
                    bookmaker_odds=odds.btts_no_odds,
                    implied_probability=implied_prob,
                    value=value,
                    confidence=confidence,
                    stake_percentage=self._calculate_stake_percentage(value, no_btts_prob),
                    expected_return=0,
                    risk_level=self._assess_risk_level(odds.btts_no_odds, no_btts_prob)
                )
                value_bets.append(bet)
        
        return value_bets
    
    def generate_betting_slips(self, value_bets: List[BetRecommendation], 
                             target_odds: List[float] = None) -> List[BettingSlip]:
        """Generate smart betting slips targeting specific odds multipliers"""
        
        if target_odds is None:
            target_odds = (self.safe_target_odds if self.safe_mode else self.config.TARGET_ODDS_MULTIPLIERS)
        
        self.logger.info(f"Generating betting slips for target odds: {target_odds}")
        
        # Restrict candidate bets to avoid combinatorial explosion
        candidates = sorted(value_bets, key=lambda b: b.value, reverse=True)
        max_candidates = getattr(self.config, 'COMBO_MAX_CANDIDATES', 20)
        candidates = candidates[:max_candidates]

        # Safe Mode: additional candidate clamp by probability and odds (already applied above, but re-guard)
        if self.safe_mode:
            candidates = [c for c in candidates if c.predicted_probability >= self.safe_min_leg_prob and c.bookmaker_odds <= self.safe_max_leg_odds]

        all_slips = []
        
        # Generate single bets
        for bet in candidates[:self.config.MAX_DAILY_BETS]:
            slip = self._create_single_bet_slip(bet)
            all_slips.append(slip)

        # Fast-exit path: skip combinations entirely if configured
        if getattr(self.config, 'SKIP_COMBO_SLIPS', False):
            self.logger.info("SKIP_COMBO_SLIPS enabled: returning only single bet slips")
            return self._filter_and_rank_slips(all_slips)
        
        # Generate combination bets for each target odds
        for target in target_odds:
            slips = self._generate_combination_slips(
                candidates, target,
                time_limit_sec=getattr(self.config, 'COMBO_GENERATION_TIME_LIMIT_SEC', 45),
                max_eval=getattr(self.config, 'COMBO_MAX_EVAL', 5000),
                per_target_limit=getattr(self.config, 'SLIPS_PER_TARGET_LIMIT', 20)
            )
            all_slips.extend(slips)
        
        # Filter and rank slips
        filtered_slips = self._filter_and_rank_slips(all_slips)
        
        self.logger.info(f"Generated {len(filtered_slips)} betting slips")
        return filtered_slips
    
    def _create_single_bet_slip(self, bet: BetRecommendation) -> BettingSlip:
        """Create a single bet slip"""
        
        stake = min(
            self.max_stake_per_bet,
            bet.stake_percentage * self.max_stake_per_bet
        )
        
        bet.expected_return = stake * bet.bookmaker_odds
        
        slip = BettingSlip(
            slip_id=f"single_{bet.match_id}_{bet.bet_type}_{bet.selection}_{uuid.uuid4().hex[:8]}",
            bets=[bet],
            total_odds=bet.bookmaker_odds,
            total_stake=stake,
            potential_return=bet.expected_return,
            win_probability=bet.predicted_probability,
            expected_value=bet.value * stake,
            risk_score=self._calculate_risk_score([bet]),
            slip_type='single',
            created_at=datetime.now()
        )
        
        return slip
    
    def _generate_combination_slips(self, value_bets: List[BetRecommendation], 
                                  target_odds: float,
                                  time_limit_sec: int = 45,
                                  max_eval: int = 5000,
                                  per_target_limit: int = 20) -> List[BettingSlip]:
        """Generate combination bets targeting specific odds"""
        
        combination_slips = []
        # Respect Safe Mode override for maximum combination size
        max_combinations = min(len(value_bets), self.max_combination_size)
        start_time = time.time()
        evaluations = 0
        # Track the closest viable combo to target as a fallback
        best_candidate = None  # tuple: (abs_diff, bets_tuple, total_odds)
        
        # Try different combination sizes
        for combo_size in range(2, max_combinations + 1):
            if combo_size > 8:  # Practical limit
                break
            
            # Generate combinations
            for combo in combinations(value_bets, combo_size):
                # Time guard
                if (time.time() - start_time) > time_limit_sec:
                    self.logger.info(f"Stopped combo generation due to time limit ({time_limit_sec}s)")
                    # If none found in-band, emit best-approx candidate if available
                    if not combination_slips and best_candidate is not None:
                        _, cand_bets, _ = best_candidate
                        slip = self._create_combination_slip(cand_bets, target_odds)
                        if slip:
                            combination_slips.append(slip)
                    return combination_slips

                total_odds = np.prod([bet.bookmaker_odds for bet in combo])
                evaluations += 1
                if evaluations >= max_eval:
                    self.logger.info(f"Stopped combo generation after max evaluations ({max_eval})")
                    if not combination_slips and best_candidate is not None:
                        _, cand_bets, _ = best_candidate
                        slip = self._create_combination_slip(cand_bets, target_odds)
                        if slip:
                            combination_slips.append(slip)
                    return combination_slips
                
                # Check if combination meets target odds (with tolerance)
                if target_odds * 0.8 <= total_odds <= target_odds * 1.2:
                    slip = self._create_combination_slip(combo, target_odds)
                    if slip:
                        combination_slips.append(slip)
                        if len(combination_slips) >= per_target_limit:
                            self.logger.info(f"Reached per-target slip limit ({per_target_limit}) for target {target_odds}")
                            return combination_slips
                
                # Track closest positive-EV candidate under risk/probability gates as fallback
                # We compute gates similarly to _create_combination_slip but cheaply here.
                try:
                    win_probability = np.prod([bet.predicted_probability for bet in combo])
                    # Quick screen on min win prob
                    if win_probability >= self.combo_min_win_prob:
                        # Approx expected value check using uniform stake heuristic
                        stake = (self.max_stake_per_bet * self.bankroll_percentage) / len(combo)
                        expected_return = stake * total_odds
                        expected_value = (win_probability * expected_return) - stake
                        if expected_value > 0:
                            # Quick risk score estimation using helper (accurate)
                            risk_score = self._calculate_risk_score(list(combo))
                            if risk_score <= self.combo_max_risk:
                                diff = abs(total_odds - target_odds)
                                if (best_candidate is None) or (diff < best_candidate[0]):
                                    best_candidate = (diff, combo, total_odds)
                except Exception:
                    pass

                # Limit combinations to prevent excessive computation
                if len(combination_slips) >= per_target_limit:
                    break
            
            if len(combination_slips) >= per_target_limit:
                break
        
        # If we didn't find any in the tolerance band, emit the best-approx candidate
        if not combination_slips and best_candidate is not None:
            diff, cand_bets, cand_total = best_candidate
            self.logger.info(
                f"No combos within ±20% of target {target_odds}. Using closest candidate with total_odds={cand_total:.2f} (diff={diff:.2f})."
            )
            slip = self._create_combination_slip(cand_bets, target_odds)
            if slip:
                combination_slips.append(slip)
        
        return combination_slips
    
    def _create_combination_slip(self, bets: Tuple[BetRecommendation], 
                               target_odds: float) -> Optional[BettingSlip]:
        """Create a combination bet slip"""
        
        # Calculate combined probabilities and odds
        total_odds = np.prod([bet.bookmaker_odds for bet in bets])
        win_probability = np.prod([bet.predicted_probability for bet in bets])
        
        # Risk assessment
        risk_score = self._calculate_risk_score(bets)
        
        # Skip high-risk combinations (configurable)
        if risk_score > self.combo_max_risk:
            return None
        
        # Calculate stake (smaller for combinations)
        base_stake = self.max_stake_per_bet * self.bankroll_percentage
        stake = base_stake / len(bets)  # Reduce stake for combinations
        
        # Calculate expected value
        expected_return = stake * total_odds
        expected_value = (win_probability * expected_return) - stake
        
        # Skip combinations with low win probability or negative EV
        if win_probability < self.combo_min_win_prob or expected_value <= 0:
            return None
        
        slip_type = {
            2: 'double',
            3: 'treble',
            4: 'four-fold',
            5: 'five-fold'
        }.get(len(bets), 'accumulator')
        
        slip = BettingSlip(
            slip_id=f"combo_{len(bets)}_{int(total_odds)}_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}",
            bets=list(bets),
            total_odds=total_odds,
            total_stake=stake,
            potential_return=expected_return,
            win_probability=win_probability,
            expected_value=expected_value,
            risk_score=risk_score,
            slip_type=slip_type,
            created_at=datetime.now()
        )
        
        return slip
    
    def _filter_and_rank_slips(self, slips: List[BettingSlip]) -> List[BettingSlip]:
        """Filter and rank betting slips by quality"""
        
        # Filter criteria
        filtered_slips = []
        
        for slip in slips:
            # Minimum win probability
            if slip.win_probability < self.combo_min_win_prob:  # config-driven minimum
                continue
            
            # Maximum risk score
            if slip.risk_score > self.combo_max_risk:
                continue
            
            # Positive expected value
            if slip.expected_value <= 0:
                continue
            
            # Reasonable odds range (apply only to combinations)
            is_single = (slip.slip_type == 'single' or len(slip.bets) == 1)
            if not is_single:
                if slip.total_odds < self.config.MIN_ODDS or slip.total_odds > self.config.MAX_ODDS:
                    continue
            else:
                # Singles: in Safe Mode, enforce per-leg caps
                if self.safe_mode:
                    b = slip.bets[0]
                    if b.predicted_probability < self.safe_min_leg_prob or b.bookmaker_odds > self.safe_max_leg_odds:
                        continue
        
        filtered_slips.append(slip)
        
        # Rank by expected value per unit risk
        filtered_slips.sort(
            key=lambda x: x.expected_value / (x.risk_score + 0.1), 
            reverse=True
        )
        
        # Limit number of slips
        return filtered_slips[:self.config.MAX_DAILY_BETS * 2]
    
    def _calculate_stake_percentage(self, value: float, probability: float) -> float:
        """Calculate optimal stake percentage using a buffered Kelly formula with clamps."""
        if value <= 0 or probability <= 0:
            return self.min_stake_pct
        # Buffered Kelly-like fraction
        kelly_fraction = value / (probability + 0.1)
        # Apply global Kelly cap
        kelly_fraction = min(kelly_fraction, self.max_kelly_fraction)
        # Clamp to configured stake range
        stake_percentage = max(self.min_stake_pct, min(kelly_fraction, self.max_stake_pct))
        return stake_percentage
    
    def _assess_risk_level(self, odds: float, probability: float) -> str:
        """Assess risk level of a bet"""
        
        # Higher odds = higher risk
        # Lower probability = higher risk
        
        risk_score = (odds - 1) * (1 - probability)
        
        if risk_score < 0.5:
            return 'Low'
        elif risk_score < 1.5:
            return 'Medium'
        else:
            return 'High'
    
    def _calculate_risk_score(self, bets: List[BetRecommendation]) -> float:
        """Calculate overall risk score for a combination of bets"""
        
        # Factors affecting risk:
        # 1. Number of bets (more bets = higher risk)
        # 2. Average odds (higher odds = higher risk)
        # 3. Confidence levels (lower confidence = higher risk)
        # 4. Correlation between bets
        
        num_bets = len(bets)
        avg_odds = np.mean([bet.bookmaker_odds for bet in bets])
        avg_confidence = np.mean([bet.confidence for bet in bets])
        
        # Base risk from number of bets
        base_risk = min(num_bets * 0.1, 0.8)
        
        # Risk from odds
        odds_risk = min((avg_odds - 1) * 0.1, 0.3)
        
        # Risk from confidence
        confidence_risk = max(0, (0.8 - avg_confidence) * 0.5)
        
        # Correlation risk (same league/time increases risk)
        correlation_risk = self._calculate_correlation_risk(bets)
        
        total_risk = base_risk + odds_risk + confidence_risk + correlation_risk
        
        return min(total_risk, 1.0)
    
    def _calculate_correlation_risk(self, bets: List[BetRecommendation]) -> float:
        """Calculate correlation risk between bets"""
        
        if len(bets) <= 1:
            return 0.0
        
        # Check for same matches (highest correlation)
        match_ids = [bet.match_id for bet in bets]
        if len(set(match_ids)) < len(match_ids):
            return 0.3  # High correlation risk
        
        # Check for same leagues
        leagues = [bet.league for bet in bets]
        league_diversity = len(set(leagues)) / len(leagues)
        
        # Check for same time periods
        times = [bet.match_time for bet in bets]
        time_spread = (max(times) - min(times)).total_seconds() / 3600  # Hours
        
        correlation_risk = 0.0
        
        # League correlation
        if league_diversity < 0.5:  # More than half in same league
            correlation_risk += 0.1
        
        # Time correlation
        if time_spread < 2:  # Within 2 hours
            correlation_risk += 0.1
        
        return correlation_risk
    
    def _teams_match(self, key1: str, key2: str) -> bool:
        """Backward-compatible simple matching if needed (deprecated)."""
        return names_match(key1, key2, self.name_strategy, self.fuzzy_threshold, self.alias_map)
    
    def get_betting_summary(self, slips: List[BettingSlip]) -> Dict[str, Any]:
        """Generate summary statistics for betting slips"""
        
        if not slips:
            return {}
        
        total_stake = sum(slip.total_stake for slip in slips)
        total_potential_return = sum(slip.potential_return for slip in slips)
        total_expected_value = sum(slip.expected_value for slip in slips)
        
        avg_odds = np.mean([slip.total_odds for slip in slips])
        avg_win_prob = np.mean([slip.win_probability for slip in slips])
        avg_risk_score = np.mean([slip.risk_score for slip in slips])
        
        slip_types = {}
        for slip in slips:
            slip_types[slip.slip_type] = slip_types.get(slip.slip_type, 0) + 1
        
        return {
            'total_slips': len(slips),
            'total_stake': total_stake,
            'total_potential_return': total_potential_return,
            'total_expected_value': total_expected_value,
            'avg_odds': avg_odds,
            'avg_win_probability': avg_win_prob,
            'avg_risk_score': avg_risk_score,
            'slip_types': slip_types,
            'roi_percentage': (total_expected_value / total_stake * 100) if total_stake > 0 else 0
        }
