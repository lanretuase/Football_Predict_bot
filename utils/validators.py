"""
Validation utilities for Football Predict Bot
"""
from typing import Dict, List, Optional, Any
from datetime import datetime


def validate_prediction(prediction: Dict) -> bool:
    """
    Validate prediction structure
    
    Args:
        prediction: Prediction dictionary
    
    Returns:
        True if valid
    """
    required_fields = ['match_id', 'home_team', 'away_team', 'prediction', 'confidence']
    
    for field in required_fields:
        if field not in prediction:
            return False
    
    # Validate confidence range
    if not (0 <= prediction['confidence'] <= 1):
        return False
    
    return True


def validate_odds(odds: float) -> bool:
    """
    Validate odds value
    
    Args:
        odds: Odds value
    
    Returns:
        True if valid
    """
    return isinstance(odds, (int, float)) and odds >= 1.0


def validate_confidence(confidence: float) -> bool:
    """
    Validate confidence value
    
    Args:
        confidence: Confidence value
    
    Returns:
        True if valid
    """
    return isinstance(confidence, (int, float)) and 0 <= confidence <= 1


def validate_stake(stake: float, bankroll: float, max_percentage: float = 0.10) -> bool:
    """
    Validate stake amount
    
    Args:
        stake: Stake amount
        bankroll: Total bankroll
        max_percentage: Maximum stake percentage
    
    Returns:
        True if valid
    """
    if stake <= 0:
        return False
    
    stake_percentage = stake / bankroll if bankroll > 0 else 1
    return stake_percentage <= max_percentage


def validate_match_data(match: Dict) -> bool:
    """
    Validate match data structure
    
    Args:
        match: Match dictionary
    
    Returns:
        True if valid
    """
    required_fields = ['home_team', 'away_team', 'league_id']
    
    for field in required_fields:
        if field not in match or not match[field]:
            return False
    
    return True


def validate_league_id(league_id: int, valid_leagues: List[int]) -> bool:
    """
    Validate league ID
    
    Args:
        league_id: League ID to validate
        valid_leagues: List of valid league IDs
    
    Returns:
        True if valid
    """
    return league_id in valid_leagues


def validate_date_range(start_date: datetime, end_date: datetime) -> bool:
    """
    Validate date range
    
    Args:
        start_date: Start date
        end_date: End date
    
    Returns:
        True if valid
    """
    return start_date <= end_date


def validate_model_input(features: Dict) -> bool:
    """
    Validate model input features
    
    Args:
        features: Feature dictionary
    
    Returns:
        True if valid
    """
    if not features:
        return False
    
    # Check for NaN or infinite values
    for key, value in features.items():
        if isinstance(value, (int, float)):
            if not (-1e10 < value < 1e10):  # Reasonable range
                return False
    
    return True


def validate_api_key(api_key: str) -> bool:
    """
    Validate API key format
    
    Args:
        api_key: API key string
    
    Returns:
        True if valid
    """
    return isinstance(api_key, str) and len(api_key) > 10


def validate_config(config: Dict) -> List[str]:
    """
    Validate configuration
    
    Args:
        config: Configuration dictionary
    
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    # Check required keys
    required_keys = ['RAPIDAPI_KEY', 'DATABASE_PATH', 'MIN_CONFIDENCE']
    for key in required_keys:
        if key not in config or not config[key]:
            errors.append(f"Missing or empty required key: {key}")
    
    # Validate confidence range
    if 'MIN_CONFIDENCE' in config:
        if not (0 <= config['MIN_CONFIDENCE'] <= 1):
            errors.append("MIN_CONFIDENCE must be between 0 and 1")
    
    # Validate bankroll
    if 'BANKROLL' in config:
        if config['BANKROLL'] <= 0:
            errors.append("BANKROLL must be greater than 0")
    
    return errors


def validate_betting_slip(slip: Dict) -> bool:
    """
    Validate betting slip structure
    
    Args:
        slip: Betting slip dictionary
    
    Returns:
        True if valid
    """
    required_fields = ['selections', 'total_odds', 'stake']
    
    for field in required_fields:
        if field not in slip:
            return False
    
    # Validate selections
    if not slip['selections'] or not isinstance(slip['selections'], list):
        return False
    
    # Validate odds
    if slip['total_odds'] < 1.0:
        return False
    
    # Validate stake
    if slip['stake'] <= 0:
        return False
    
    return True


def sanitize_input(text: str) -> str:
    """
    Sanitize user input
    
    Args:
        text: Input text
    
    Returns:
        Sanitized text
    """
    # Remove potentially dangerous characters
    dangerous_chars = ['<', '>', '&', '"', "'", '\\', '/']
    sanitized = text
    
    for char in dangerous_chars:
        sanitized = sanitized.replace(char, '')
    
    return sanitized.strip()


def validate_email(email: str) -> bool:
    """
    Validate email format
    
    Args:
        email: Email address
    
    Returns:
        True if valid
    """
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))
