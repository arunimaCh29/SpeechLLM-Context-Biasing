"""
Centralized Logging Configuration for SpeechLLM

This module provides a centralized logging setup for all SpeechLLM components.
"""

import logging
import os
from typing import Optional


def setup_logging(
    name: Optional[str] = None,
    log_file: Optional[str] = None,
    log_dir: str = "."
) -> logging.Logger:
    """
    Setup centralized logging configuration.
    
    Args:
        name: Logger name (defaults to module name if None)
        log_file: Log filename (defaults to module_name.log if None)
        log_dir: Directory to store log files
        
    Returns:
        Configured logger instance
    """
    # Use module name if not provided
    logger_name = name if name else __name__
    logger = logging.getLogger(logger_name)
    
    # Clear any existing handlers
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Ensure log directory exists
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    # Create file handler
    if log_file:
        file_path = os.path.join(log_dir, log_file)
    else:
        # Default log file based on logger name
        default_log_file = f"{logger_name.split('.')[-1]}.log"
        file_path = os.path.join(log_dir, default_log_file)
    
    file_handler = logging.FileHandler(file_path)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # Create stream handler
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    
    return logger


def get_logger(
    name: Optional[str] = None,
    log_file: Optional[str] = None,
    log_dir: str = "logs"
) -> logging.Logger:
    """
    Get or create a logger with centralized configuration.
    
    This is a convenience function that returns an existing logger if it exists,
    or creates a new one with the centralized configuration.
    
    Args:
        name: Logger name (defaults to module name if None)
        log_file: Log filename (defaults to module_name.log if None)
        log_dir: Directory to store log files
        
    Returns:
        Logger instance
    """
    logger_name = name if name else __name__
    logger = logging.getLogger(logger_name)
    
    # If logger already has handlers, return it as-is
    if logger.handlers:
        return logger
    
    # Otherwise, set up the logger
    return setup_logging(name=name, log_file=log_file, log_dir=log_dir)
