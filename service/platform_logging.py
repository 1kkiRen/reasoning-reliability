"""Единый логгер платформы: JSON-строки в stdout по контракту platform.log/v1.

Использование:
    from service.platform_logging import get_logger
    log = get_logger("entrypoint.generate")
    log.info("event", extra={"attributes": {"event.name": "generate.start", "dataset": "gsm8k"}})
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from logging import LogRecord
from typing import Any, Dict, Optional

_LOG_SCHEMA = "platform.log/v1"
_SEVERITY_MAP = {
    logging.DEBUG: "debug",
    logging.INFO: "info",
    logging.WARNING: "warn",
    logging.ERROR: "error",
    logging.CRITICAL: "fatal",
}


def _now_rfc3339_ms() -> str:
    return (
        datetime.now(timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{int((time.time() % 1) * 1000):03d}Z"
    )


class _PlatformLogFormatter(logging.Formatter):
    """Преобразует LogRecord в одну JSON-строку по контракту platform.log/v1."""

    def format(self, record: LogRecord) -> str:
        try:
            ts = _now_rfc3339_ms()
        except Exception:
            ts = "1970-01-01T00:00:00.000Z"
        level = _SEVERITY_MAP.get(record.levelno, "info")
        message = record.getMessage()
        if record.exc_info:
            try:
                exc_text = "".join(traceback.format_exception(*record.exc_info))
            except Exception:
                exc_text = str(record.exc_info)
            message = f"{message}: {exc_text}" if message else exc_text
        attributes: Dict[str, Any] = {}
        attrs_extra = getattr(record, "attributes", None)
        if isinstance(attrs_extra, dict):
            attributes.update(attrs_extra)
        for k, v in record.__dict__.items():
            if k.startswith("attr_") and k not in attributes:
                attributes[k[5:]] = v
        run_id = os.environ.get("RUN_ID")
        if run_id:
            run_block = attributes.setdefault("run", {})
            if isinstance(run_block, dict):
                run_block.setdefault("uuid", run_id)
        payload: Dict[str, Any] = {
            "timestamp": ts,
            "level": level,
            "message": message,
            "log_schema_version": _LOG_SCHEMA,
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
            "line": str(record.lineno),
        }
        rid = os.environ.get("PLATFORM_REQUEST_ID") or str(uuid.uuid4())
        payload["request_id"] = rid
        if record.exc_info:
            payload["exception"] = {
                "type": getattr(record.exc_info[0], "__name__", "Exception"),
                "message": str(record.exc_info[1]) if record.exc_info[1] else "",
            }
        if attributes:
            payload["attributes"] = attributes
        return json.dumps(payload, ensure_ascii=False)


class _SafeStream:
    """Потокобезопасный write в stdout."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        with self._lock:
            return self._stream.write(s)

    def flush(self) -> None:
        with self._lock:
            self._stream.flush()


_configured = False


def configure(level: int = logging.INFO) -> logging.Logger:
    """Настраивает корневой логгер на вывод platform.log/v1 в stdout."""
    global _configured
    if _configured:
        return logging.getLogger("service.platform")
    root = logging.getLogger()
    root.handlers = []
    try:
        from PlatformAPI.utils import setup_logger
    except ImportError:
        handler = logging.StreamHandler(stream=_SafeStream(sys.stdout))
        handler.setFormatter(_PlatformLogFormatter())
        handler.setLevel(level)
        root.addHandler(handler)
        root.setLevel(level)
    else:
        setup_logger(root, level=level)
        for handler in root.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setStream(_SafeStream(sys.stdout))
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True
    return logging.getLogger("service.platform")


def get_logger(name: str) -> logging.Logger:
    configure()
    return logging.getLogger(name)


def run_with_platform_logs(args, *, cwd, env, timeout, stage):
    """Relay both child streams into the platform journal without wrapping JSON twice."""
    import signal
    import subprocess

    log = get_logger(f"pipeline.{stage}")

    def relay(stream, source):
        with stream:
            for raw in stream:
                # Progress bars overwrite their current line; keep the last update.
                message = raw.rstrip("\r\n").rsplit("\r", 1)[-1].strip()
                if not message:
                    continue
                try:
                    payload = json.loads(message)
                except (ValueError, TypeError):
                    payload = None
                if isinstance(payload, dict) and payload.get("log_schema_version") == _LOG_SCHEMA:
                    # Preserve severity and context from the child's formatter.
                    attrs = payload.setdefault("attributes", {})
                    if not isinstance(attrs, dict):
                        attrs = payload["attributes"] = {}
                    run = attrs.setdefault("run", {})
                    if not isinstance(run, dict):
                        run = attrs["run"] = {}
                    run.setdefault("uuid", env.get("RUN_ID", ""))
                    attrs.setdefault("stage", stage)
                    attrs.setdefault("stream", source)
                    for handler in logging.getLogger().handlers:
                        handler.stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        handler.flush()
                else:
                    severity = logging.INFO
                    upper = message.upper()
                    if "TRACEBACK" in upper or "ERROR" in upper or "EXCEPTION" in upper:
                        severity = logging.ERROR
                    elif "WARNING" in upper or "[WARN]" in upper:
                        severity = logging.WARNING
                    log.log(severity, message, extra={"attributes": {"stage": stage, "stream": source}})

    with subprocess.Popen(
        args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace", bufsize=1, start_new_session=True,
    ) as process:
        threads = [threading.Thread(target=relay, args=(stream, source), daemon=True)
                   for stream, source in ((process.stdout, "stdout"), (process.stderr, "stderr"))]
        for thread in threads:
            thread.start()
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            log.error("Превышено время выполнения этапа", extra={"attributes": {"stage": stage, "timeout": timeout}})
            return 124
        finally:
            for thread in threads:
                thread.join(timeout=3)
