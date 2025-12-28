"""
Configuration management utilities.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}")
        return get_default_config()
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Output path for YAML file
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved config to {config_path}")


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration.
    
    Returns:
        Default configuration dictionary
    """
    return {
        'temporal': {
            'target_frames': 90,
            'source_fps': 30,
            'interpolation': 'linear'
        },
        'joints': {
            'num_joints': 25,
            'coordinates': 3
        },
        'normalization': {
            'root_centering': True,
            'root_joint': 0,
            'scale_normalization': True,
            'orientation_normalization': True
        },
        'output': {
            'base_dir': 'data/processed',
            'save_format': 'npy',
            'create_combined': True
        },
        'splits': {
            'train': 0.8,
            'val': 0.1,
            'test': 0.1,
            'random_seed': 42
        }
    }


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    Recursively merge override config into base config.
    
    Args:
        base: Base configuration
        override: Override configuration
        
    Returns:
        Merged configuration
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    
    return result


class Config:
    """
    Configuration class with attribute access.
    """
    
    def __init__(self, config_dict: Optional[Dict] = None):
        """
        Initialize config.
        
        Args:
            config_dict: Configuration dictionary
        """
        self._config = config_dict or {}
    
    def __getattr__(self, name: str) -> Any:
        if name.startswith('_'):
            return super().__getattribute__(name)
        
        value = self._config.get(name)
        if isinstance(value, dict):
            return Config(value)
        return value
    
    def __getitem__(self, key: str) -> Any:
        return self._config.get(key)
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)
    
    def to_dict(self) -> Dict:
        return self._config.copy()
    
    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        return cls(load_config(path))
