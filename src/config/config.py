import json
import logging
import os
from pathlib import Path
import requests
import torch

logger = logging.getLogger(__name__)

class Config:
    """Loads configuration from a JSON file and handles downloads."""
    def __init__(self, path: str = "config.json"):
        config_path = os.environ.get("CONFIG_PATH", path)
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        data = json.loads(p.read_text())
        # file paths
        self.TRANSACTIONS_PATH = Path(data["TRANSACTIONS_PATH"])
        self.MODEL_PATH        = Path(data.get("MODEL_PATH", "model.pt"))
        # optional download URLs
        self.TRANSACTIONS_URL = data.get("TRANSACTIONS_URL", "")
        # training params
        self.DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.BATCH_SIZE = data.get("BATCH_SIZE", 64)
        self.NUM_EPOCHS = data.get("NUM_EPOCHS", 10)
        self.LR         = data.get("LR", 1e-5)
        self.HIDDEN_DIM = data.get("HIDDEN_DIM", 32)
        self.NEIGHBORS  = data.get("NEIGHBORS", [10,10])
        # API
        self.API_HOST = data.get("API_HOST", "0.0.0.0")
        self.API_PORT = data.get("API_PORT", 8000)

    def download_if_needed(self, url: str, dest: Path):
        if not url or dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading {url} → {dest}")
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            logger.info(f"Saved {dest}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to download {url}: {e}")
            if dest.exists():
                dest.unlink() # Clean up incomplete download
