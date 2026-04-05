import json
import os

_config = None

def get_config():
    """Load config.json once and cache it. All other files call this."""
    global _config
    if _config is None:
        config_path = os.path.join(os.path.dirname(__file__), "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError("config.json not found. Create it first.")
        with open(config_path, "r") as f:
            _config = json.load(f)
    return _config
