"""
Helper utility functions for Football Predict Bot
"""
import json
import pickle
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import pandas as pd


def calculate_kelly_stake(probability: float, odds: float, fraction: float = 0.25) -> float:
    """
    Calculate Kelly Criterion stake
    
    Args:
        probability: Win probability (0-1)
        odds: Decimal odds
        fraction: Fractional Kelly (0.25 = quarter Kelly for conservative)
    
    Returns:
        Stake percentage (0-1)
    """
    if probability <= 0 or odds <= 1:
        return 0.0
    
    # Kelly formula: (probability * odds - 1) / (odds - 1)
    kelly = (probability * odds - 1) / (odds - 1)
    
    # Apply fractional Kelly for safety
    kelly = max(0, kelly * fraction)
    
    # Cap at reasonable maximum
    return min(kelly, 0.10)  # Max 10% of bankroll


def calculate_value_edge(predicted_prob: float, odds: float) -> float:
    """
    Calculate value edge for a bet
    
    Args:
        predicted_prob: Predicted probability (0-1)
        odds: Decimal odds
    
    Returns:
        Value edge (positive means value bet)
    """
    implied_prob = 1 / odds
    return predicted_prob - implied_prob


def format_odds(odds: float) -> str:
    """Format odds for display"""
    return f"{odds:.2f}"


def format_confidence(confidence: float) -> str:
    """Format confidence percentage"""
    return f"{confidence * 100:.1f}%"


def parse_match_date(date_str: str) -> datetime:
    """
    Parse match date from various formats
    
    Args:
        date_str: Date string in various formats
    
    Returns:
        datetime object
    """
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    raise ValueError(f"Unable to parse date: {date_str}")


def get_team_form(recent_matches: List[Dict]) -> str:
    """
    Calculate team form from recent matches
    
    Args:
        recent_matches: List of recent match results
    
    Returns:
        Form string (e.g., "WWDLL")
    """
    form = []
    for match in recent_matches[-5:]:  # Last 5 matches
        if match.get('result') == 'W':
            form.append('W')
        elif match.get('result') == 'D':
            form.append('D')
        else:
            form.append('L')
    return ''.join(form)


def calculate_streak(recent_matches: List[Dict]) -> Dict[str, int]:
    """
    Calculate win/loss/draw streaks
    
    Args:
        recent_matches: List of recent match results
    
    Returns:
        Dictionary with streak information
    """
    if not recent_matches:
        return {"type": None, "length": 0}
    
    current_result = recent_matches[0].get('result')
    streak_length = 1
    
    for match in recent_matches[1:]:
        if match.get('result') == current_result:
            streak_length += 1
        else:
            break
    
    return {
        "type": current_result,
        "length": streak_length
    }


def save_predictions(predictions: List[Dict], filepath: str, format: str = 'json'):
    """
    Save predictions to file
    
    Args:
        predictions: List of prediction dictionaries
        filepath: Output file path
        format: Output format ('json', 'csv', 'pickle')
    """
    if format == 'json':
        with open(filepath, 'w') as f:
            json.dump(predictions, f, indent=2, default=str)
    elif format == 'csv':
        df = pd.DataFrame(predictions)
        df.to_csv(filepath, index=False)
    elif format == 'pickle':
        with open(filepath, 'wb') as f:
            pickle.dump(predictions, f)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_predictions(filepath: str, format: str = 'json') -> List[Dict]:
    """
    Load predictions from file
    
    Args:
        filepath: Input file path
        format: Input format ('json', 'csv', 'pickle')
    
    Returns:
        List of prediction dictionaries
    """
    if format == 'json':
        with open(filepath, 'r') as f:
            return json.load(f)
    elif format == 'csv':
        df = pd.DataFrame(filepath)
        return df.to_dict('records')
    elif format == 'pickle':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    else:
        raise ValueError(f"Unsupported format: {format}")


def calculate_roi(stakes: List[float], returns: List[float]) -> float:
    """
    Calculate Return on Investment
    
    Args:
        stakes: List of stake amounts
        returns: List of return amounts
    
    Returns:
        ROI percentage
    """
    total_stake = sum(stakes)
    total_return = sum(returns)
    
    if total_stake == 0:
        return 0.0
    
    return ((total_return - total_stake) / total_stake) * 100


def get_confidence_tier(confidence: float) -> str:
    """
    Get confidence tier label
    
    Args:
        confidence: Confidence value (0-1)
    
    Returns:
        Tier label
    """
    if confidence >= 0.90:
        return "Tier 1 (Excellent)"
    elif confidence >= 0.75:
        return "Tier 2 (Good)"
    elif confidence >= 0.60:
        return "Tier 3 (Fair)"
    else:
        return "Low Confidence"


def is_recent_match(match_date: datetime, days: int = 7) -> bool:
    """
    Check if match is recent
    
    Args:
        match_date: Match datetime
        days: Number of days to consider recent
    
    Returns:
        True if match is recent
    """
    cutoff = datetime.now() - timedelta(days=days)
    return match_date >= cutoff


def filter_active_leagues(leagues: Dict, active_ids: List[int]) -> Dict:
    """
    Filter leagues by active IDs
    
    Args:
        leagues: Dictionary of all leagues
        active_ids: List of active league IDs
    
    Returns:
        Filtered league dictionary
    """
    return {lid: info for lid, info in leagues.items() if lid in active_ids}


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if division fails
    
    Returns:
        Division result or default
    """
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ZeroDivisionError):
        return default


def normalize_team_name(team_name: str) -> str:
    """
    Normalize team name for consistent matching
    
    Args:
        team_name: Original team name
    
    Returns:
        Normalized team name
    """
    # Convert to lowercase
    normalized = team_name.lower()
    
    # Remove common prefixes/suffixes
    remove_terms = ['fc', 'afc', 'bfc', 'cf', 'sc', 'united', 'city']
    for term in remove_terms:
        normalized = normalized.replace(f' {term}', '').replace(f'{term} ', '')
    
    # Remove extra spaces
    normalized = ' '.join(normalized.split())
    
    return normalized.strip()
