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

    # U#12 用量与成本治理（阶段 5）
    # 会话级 token 预算上限（每「次分析」）；超限则决策节点中止 LLM 调用并降级。
    # 调至 100k：复杂样品（20+ 元素）Assign 的 ReAct 需 >50k，50k 会降级成确定性归属。
    session_budget_tokens: int = Field(default=100000, alias="SMARTRUM_SESSION_BUDGET_TOKENS")
    # token 价格估算（¥/百万 token，DeepSeek-chat 量级；env 可覆盖）。仅用于成本透明展示。
    token_price_in_per_mtok: float = Field(default=0.5, alias="SMARTRUM_TOKEN_PRICE_IN")
    token_price_out_per_mtok: float = Field(default=2.0, alias="SMARTRUM_TOKEN_PRICE_OUT")
    # UI 鉴权（U#12）：非空时 Streamlit 入口要求密码；空=开发开放模式。
    ui_password: str = Field(default="", alias="SMARTRUM_UI_PASSWORD")

    # FP 物理反演（阶段 7）：定量 tier 选择 + 仪器参数。
    # quant_tier: tier_a（经验半定量，默认）/ tier_c（FP 物理反演，实验性，失败回退 tier_a）。
    quant_tier: str = Field(default="tier_a", alias="SMARTRUM_QUANT_TIER")
    fp_tube_kv: float = Field(default=50.0, alias="SMARTRUM_FP_TUBE_KV")
    fp_anode: str = Field(default="Rh", alias="SMARTRUM_FP_ANODE")
    fp_incidence_deg: float = Field(default=45.0, alias="SMARTRUM_FP_INCIDENCE_DEG")
    fp_takeoff_deg: float = Field(default=45.0, alias="SMARTRUM_FP_TAKEOFF_DEG")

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


def estimate_cost_yuan(tokens_in: int, tokens_out: int, settings: "Settings | None" = None) -> float:
    """估算单次分析的 LLM 费用（¥，U#12 成本透明）。

    价格取 settings 的每百万 token 单价；tokens 为该次分析各节点累计。
    仅作估算展示，不计费。
    """
    s = settings or get_settings()
    return round(tokens_in / 1_000_000 * s.token_price_in_per_mtok
                 + tokens_out / 1_000_000 * s.token_price_out_per_mtok, 4)
