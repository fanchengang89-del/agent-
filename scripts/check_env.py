"""Diagnostics for the local Ollama / embedding / Milvus setup.

Run from the project root with the virtualenv Python:

    python scripts/check_env.py
"""

from __future__ import annotations

import importlib.metadata as metadata
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402

from app.config import Settings  # noqa: E402


def installed(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "未安装"


def has_model(models: list[str], requested: str) -> bool:
    return any(
        model == requested or model.split(":")[0] == requested.split(":")[0]
        for model in models
    )


def main() -> int:
    settings = Settings()
    print("Python:", sys.version.split()[0])
    print("项目目录:", PROJECT_ROOT)
    print("配置：")
    print(f"  LLM_MODE={settings.llm_mode}, CHAT_MODEL={settings.chat_model}")
    print(f"  EMBED_PROVIDER={settings.embed_provider}, EMBED_MODEL={settings.embed_model}")
    print(f"  VECTOR_BACKEND={settings.vector_backend}, MILVUS_URI={settings.milvus_uri}")
    print(f"  WEB_SEARCH_ENABLED={settings.web_search_enabled}, KEY_ENV={settings.web_search_api_key_env}")
    print(f"  DATA_DIR={settings.data_dir}")
    print("关键依赖：")
    for package in [
        "fastapi",
        "langchain",
        "langchain-core",
        "langchain-ollama",
        "langchain-community",
        "langchain-experimental",
        "pymilvus",
        "pypdf",
    ]:
        print(f"  {package}: {installed(package)}")

    problems: list[str] = []
    models: list[str] | None = None
    try:
        response = httpx.get(
            f"{settings.ollama_base_url.rstrip('/')}/api/tags",
            timeout=5,
            trust_env=False,
        )
        response.raise_for_status()
        models = [item.get("name", "") for item in response.json().get("models", [])]
        print("\nOllama 可用，已安装模型:", ", ".join(models) if models else "（无）")
    except (httpx.HTTPError, ValueError) as exc:
        problems.append("无法连接 Ollama：" + str(exc))
        print("\nOllama: 无法连接", settings.ollama_base_url)

    if settings.llm_mode == "ollama":
        if models is not None and not has_model(models, settings.chat_model):
            problems.append(
                f"Ollama 中缺少对话模型 {settings.chat_model}，请执行："
                f"ollama pull {settings.chat_model}"
            )
            print(f"  缺少对话模型 {settings.chat_model}")
    if settings.embed_provider == "ollama":
        if models is not None and not has_model(models, settings.embed_model):
            problems.append(
                f"Ollama 中缺少 Embedding 模型 {settings.embed_model}，请执行："
                f"ollama pull {settings.embed_model}"
            )
            print(f"  缺少 Embedding 模型 {settings.embed_model}")

    if settings.web_search_enabled:
        key_env = settings.web_search_api_key_env
        key_present = bool(os.environ.get(key_env, "").strip())
        if key_present:
            print(
                "\n联网搜索：已配置 "
                f"{key_env}（DeepSeek Search API，{settings.web_search_count} 条/次；"
                "自检不发起付费搜索）"
            )
        else:
            problems.append(
                f"联网搜索已启用，但未找到系统环境变量 {key_env}，search_web 将不可用。"
            )
            print(f"\n联网搜索：未找到环境变量 {key_env}，search_web 将不可用")
    else:
        print("\n联网搜索：已通过 WEB_SEARCH_ENABLED=false 关闭")

    if settings.vector_backend == "milvus":
        try:
            from pymilvus import MilvusClient

            client = MilvusClient(
                uri=settings.milvus_uri,
                token=settings.milvus_token or "",
                timeout=5,
            )
            collections = client.list_collections()
            client.close()
            print("\nMilvus 可用，现有集合:", ", ".join(collections) if collections else "（无）")
        except Exception as exc:  # noqa: BLE001
            problems.append(
                "无法连接 Milvus，请执行 docker compose up -d --wait。错误：" + str(exc)
            )
            print("\nMilvus: 无法连接")

    if problems:
        print("\n需要处理：")
        for problem in problems:
            print(" -", problem)
        return 1

    print("\n环境检查通过。")
    print("启动：python launch.py（或双击 start.cmd）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
