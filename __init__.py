"""
Football Predict Bot - Advanced ML-Powered Football Prediction System

Modules:
- btts: Both Teams To Score predictions
- double_chance: Double Chance market predictions  
- even_odd: Even/Odd goals predictions
- core: Core functionality (data collection, ML models, betting engine)
- utils: Utility functions
"""

__version__ = "1.0.0"
__author__ = "Lanre Tuase"
__description__ = "Advanced Football Prediction Bot with ML models"

from . import config

__all__ = ['config', 'btts', 'double_chance', 'even_odd', 'core', 'utils']
