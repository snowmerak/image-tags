from dataclasses import dataclass, field


@dataclass(frozen=True)
class OpenAIEndpointConfig:
    base_url: str
    model: str
    api_key: str = "lm-studio"
    timeout_seconds: float = 120.0


@dataclass(frozen=True)
class AppConfig:
    embedding: OpenAIEndpointConfig = field(
        default_factory=lambda: OpenAIEndpointConfig(
            base_url="http://macmini:1234/v1",
            model="text-embedding-qwen3-embedding-0.6b",
        )
    )
    chat: OpenAIEndpointConfig = field(
        default_factory=lambda: OpenAIEndpointConfig(
            base_url="http://macmini:11888/v1",
            model="gemma-4-26B-A4B-it-uncensored-abliterix-MLX-4bit-mixed_4_6",
            timeout_seconds=300.0,
        )
    )


DEFAULT_CONFIG = AppConfig()
