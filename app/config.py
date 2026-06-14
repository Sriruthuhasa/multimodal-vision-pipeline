from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    VISION_MODEL: str = "gpt-4o"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    MAX_IMAGE_SIZE_MB: int = 20
    MAX_PDF_PAGES: int = 50
    REDIS_URL: str = "redis://redis:6379"
    class Config:
        env_file = ".env"

settings = Settings()
