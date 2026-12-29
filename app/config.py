"""Loads config.yaml into typed objects, so a typo fails at startup, not mid-request."""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    base_url: str


class Target(BaseModel):
    provider: str
    model: str


class GatewayConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    models: dict[str, list[Target]] = Field(min_length=1)


def load_config() -> GatewayConfig:
    default = Path(__file__).with_name("config.yaml")
    path = Path(os.environ.get("GATEWAY_CONFIG", default))
    config = GatewayConfig.model_validate(yaml.safe_load(path.read_text()))
    if url := os.environ.get("OLLAMA_BASE_URL"):
        config.providers["ollama"].base_url = url
    return config
