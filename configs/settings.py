from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    google_api_key: str
    tavily_api_key: str
    model_name: str = "gemini-3.1-flash-lite"
    random_seed: int = 42
    test_size: float = 0.2
    val_size: float = 0.1
    experiments_dir: str = "./experiments"

    class Config:
        env_file = ".env"


settings = Settings()