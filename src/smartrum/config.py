"""全局配置：从环境变量/.env 读取 API key、模型名、输出路径。

阶段 1 仅做配置加载；后续阶段通过 `get_settings()` 取配置。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """运行配置。优先级：环境变量 > .env > 默认值。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="SMARTRUM_",
        extra="ignore",
    )

    # LLM（DeepSeek 官方，OpenAI 兼容协议）
    llm_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    llm_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    main_model: str = Field(default="deepseek-v4-flash")
    lite_model: str = Field(default="deepseek-v4-flash")

    # 路径
    output_dir: Path = Field(default=Path("outputs"))

    # 项目根（src/smartrum 的上两级）
    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def samples_dir(self) -> Path:
        return self.project_root / "data" / "samples"

    @property
    def reference_dir(self) -> Path:
        return self.project_root / "data" / "reference"

    def ensure_dirs(self) -> None:
        """创建运行期需要的目录（幂等）。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reference_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """单例 Settings（lru_cache 复用，避免重复读 .env）。"""
    return Settings()  # type: ignore[call-arg]
