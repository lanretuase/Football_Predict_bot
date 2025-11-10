"""
Logging configuration for the Football Prediction Bot
"""
import logging
import os
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler
import sys

class SafeFormatter(logging.Formatter):
    """Formatter that ensures output can be encoded by target stream encoding."""
    def __init__(self, fmt=None, datefmt=None, style='%', stream_encoding='utf-8'):
        super().__init__(fmt=fmt, datefmt=datefmt, style=style)
        self.stream_encoding = stream_encoding or 'utf-8'

    def format(self, record):
        msg = super().format(record)
        try:
            msg.encode(self.stream_encoding)
            return msg
        except Exception:
            # Replace unencodable characters
            return msg.encode(self.stream_encoding, errors='replace').decode(self.stream_encoding, errors='replace')

class EncodingSanitizerFilter(logging.Filter):
    """Filter that ensures record.msg is encodable in target encoding by replacing unencodable chars."""
    def __init__(self, stream_encoding='utf-8'):
        super().__init__()
        self.stream_encoding = stream_encoding or 'utf-8'

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
            try:
                text.encode(self.stream_encoding)
            except Exception:
                safe = text.encode(self.stream_encoding, errors='replace').decode(self.stream_encoding, errors='replace')
                # Update both msg and args to avoid double-formatting issues
                record.msg = safe
                record.args = ()
        except Exception:
            pass
        return True

def setup_logging(level="INFO", config=None):
    """Setup logging configuration"""
    # Suppress third-party library logs
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('selenium').setLevel(logging.WARNING)
    logging.getLogger('asyncio').setLevel(logging.WARNING)
    logging.raiseExceptions = False
    
    # Create logs directory
    if config and hasattr(config, 'LOG_FILE_PATH'):
        log_dir = Path(config.LOG_FILE_PATH).parent
    else:
        log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    logger = logging.getLogger()
    if config and hasattr(config, 'LOG_LEVEL'):
        logger.setLevel(getattr(logging, config.LOG_LEVEL.upper().strip()))
    else:
        logger.setLevel(getattr(logging, level.upper().strip()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Determine desired console encoding based on config
    prefer_plain = getattr(config, 'LOG_PLAIN_CONSOLE', True)
    console_encoding = 'ascii' if prefer_plain else 'utf-8'
    # Use a safe formatter for console (respect console encoding)
    simple_formatter = SafeFormatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S',
        stream_encoding=console_encoding
    )
    
    # File handler with rotation
    file_handler = RotatingFileHandler(
        config.LOG_FILE_PATH,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Console handler (UTF-8 safe)
    # Some Windows consoles default to cp1252; try to reconfigure stdout/stderr first
    try:
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    # Wrap stream with ASCII or UTF-8 depending on config preference
    try:
        import io
        if prefer_plain:
            safe_stdout = io.TextIOWrapper(getattr(sys.stdout, 'buffer', sys.stdout), encoding=console_encoding, errors='replace')
        else:
            safe_stdout = io.TextIOWrapper(getattr(sys.stdout, 'buffer', sys.stdout), encoding=console_encoding, errors='replace')
    except Exception:
        safe_stdout = sys.stdout
        console_encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    console_handler = logging.StreamHandler(safe_stdout)
    console_handler.setLevel(getattr(logging, config.LOG_LEVEL.upper().strip()))
    console_handler.setFormatter(simple_formatter)
    console_handler.addFilter(EncodingSanitizerFilter(console_encoding))
    logger.addHandler(console_handler)
    
    # Create separate loggers for different components
    loggers = {
        'data_collector': logging.getLogger('data_collector'),
        'odds_scraper': logging.getLogger('odds_scraper'),
        'ml_models': logging.getLogger('ml_models'),
        'betting_engine': logging.getLogger('betting_engine'),
        'telegram_bot': logging.getLogger('telegram_bot'),
        'database': logging.getLogger('database')
    }
    
    # Performance logger (separate file)
    if config.ENABLE_PERFORMANCE_TRACKING:
        perf_handler = RotatingFileHandler(
            log_dir / 'performance.log',
            maxBytes=5*1024*1024,  # 5MB
            backupCount=3
        )
        perf_handler.setLevel(logging.INFO)
        perf_handler.setFormatter(detailed_formatter)
        
        perf_logger = logging.getLogger('performance')
        perf_logger.addHandler(perf_handler)
        perf_logger.setLevel(logging.INFO)
    
    # Error logger (separate file for errors only)
    error_handler = RotatingFileHandler(
        log_dir / 'errors.log',
        maxBytes=5*1024*1024,  # 5MB
        backupCount=3
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(detailed_formatter)
    
    error_logger = logging.getLogger('errors')
    error_logger.addHandler(error_handler)
    error_logger.setLevel(logging.ERROR)
    
    # Log startup message
    logger.info("="*50)
    logger.info("Football Prediction Bot - Logging Initialized")
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Log Level: {config.LOG_LEVEL}")
    logger.info(f"Log File: {config.LOG_FILE_PATH}")
    logger.info("="*50)
    
    return logger
