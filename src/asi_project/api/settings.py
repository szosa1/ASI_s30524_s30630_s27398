from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    model_dir: str = "data/06_models/packages/baseline_logreg"
    persistence: Literal["sql", "disabled"] = "disabled"
    database_url: str = "sqlite:///data/predictions.db"
    api_key: str
