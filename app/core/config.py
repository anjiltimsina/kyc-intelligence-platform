from pydantic_settings import BaseSettings , SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file = ".env" , case_sensitive= False)

    # Database
    postgres_user : str
    postgres_password : str
    postgres_db : str
    postgres_host : str = "db"
    postgres_port : int = 5432

    @property 
    def database_url(self) ->str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"    
        )
#After ysign teh property no parenthseis is needed.
    @property 
    def sync_database_url(self) ->str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"          
        )
    
    #Redis
    redis_url : str = "redis://redis:6379"

    #App
    Secret_key : str
    debug : bool = False
    Log_level : str =  "INFO"
    #OCR
    ocr_language: str = "en"
    ocr_use_gpu : bool = False

settings = Settings()