"""
Configuration loader.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load configuration from YAML files."""
    config = {}

    # Load default settings
    default_settings = Path(__file__).parent / "settings.yaml"
    if default_settings.exists():
        with open(default_settings) as f:
            config = yaml.safe_load(f) or {}

    # Load model configs
    model_config = Path(__file__).parent / "models.yaml"
    if model_config.exists():
        with open(model_config) as f:
            models = yaml.safe_load(f) or {}
            config["models"] = models.get("models", {})

    # Override with user config if provided
    if config_path and config_path.exists():
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
            config = _deep_merge(config, user_config)

    return config


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result