from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Detector"
    debug: bool = True

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent.parent
    models_dir: Path = base_dir / "models" / "pretrained"
    datasets_dir: Path = base_dir / "datasets"
    uploads_dir: Path = base_dir / "uploads"

    # YOLO
    default_model: str = "yolov8n.pt"
    confidence_threshold: float = 0.25

    # NASA FIRMS
    firms_api_key: str = ""
    firms_base_url: str = "https://firms.modaps.eosdis.nasa.gov/api"

    # Sentinel Hub
    sentinel_client_id: str = ""
    sentinel_client_secret: str = ""

    # Training
    max_epochs: int = 100
    default_imgsz: int = 640

    model_config = {"env_file": ".env", "env_prefix": "DETECTOR_"}


settings = Settings()
