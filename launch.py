"""Convenience launcher used by start.cmd."""

from __future__ import annotations

import socket
import threading
import time
import webbrowser

import httpx
import uvicorn
from dotenv import load_dotenv

from app.config import PROJECT_ROOT, Settings


def _open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            response = httpx.get(url, timeout=1.0, trust_env=False)
            if response.status_code == 200:
                webbrowser.open(url)
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    settings = Settings()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((settings.app_host, settings.app_port))
        except OSError:
            listener.bind((settings.app_host, 0))
        port = listener.getsockname()[1]
    url = f"http://{settings.app_host}:{port}"
    print(f"知识库助手地址：{url}", flush=True)
    print("按 Ctrl+C 停止服务。", flush=True)
    if settings.open_browser:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
