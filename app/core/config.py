from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Ganges AI"
    app_env: str = "development"
    database_url: str = ""
    cloudinary_cloud_name: str = ""
    cloudinary_api_key: str = ""
    cloudinary_api_secret: str = ""
    model_checkpoint: str = "checkpoints/ganges-starter.pt"
    model_checkpoint_url: str = Field(
        default="", validation_alias="GANGES_MODEL_CHECKPOINT_URL"
    )
    tokenizer_url: str = Field(
        default="", validation_alias="GANGES_TOKENIZER_URL"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
