"""Dependency-free localhost HTTP application for the EDCA workbench."""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from pydantic import ValidationError

from edca.errors import EdcaError
from edca.review import ReviewAction
from edca.workbench.models import ModelSettings
from edca.workbench.service import WorkbenchService

_STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"


def _json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, default=str) + "\n").encode("utf-8")


def _content_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


class WorkbenchWebApplication:
    """Small request router kept independent from the HTTP server for tests."""

    def __init__(self, service: WorkbenchService) -> None:
        self.service = service

    def get(self, path: str) -> tuple[int, object]:
        if path == "/api/bootstrap":
            return HTTPStatus.OK, self.service.bootstrap()
        match = re.fullmatch(r"/api/batches/([^/]+)", path)
        if match:
            return HTTPStatus.OK, self.service.get_batch(unquote(match.group(1))).model_dump(
                mode="json"
            )
        match = re.fullmatch(r"/api/batches/([^/]+)/reviews", path)
        if match:
            return HTTPStatus.OK, {
                "items": self.service.review_queue(unquote(match.group(1)))
            }
        return HTTPStatus.NOT_FOUND, {"error": "接口不存在"}

    def post(self, path: str, payload: dict[str, object]) -> tuple[int, object]:
        if path == "/api/batches":
            record = self.service.create_batch(
                name=str(payload.get("name") or ""),
                source_id=str(payload.get("source_id") or ""),
                profile_id=str(payload.get("profile_id") or ""),
            )
            return HTTPStatus.CREATED, record.model_dump(mode="json")

        match = re.fullmatch(r"/api/batches/([^/]+)/prepare", path)
        if match:
            record = self.service.start_prepare(unquote(match.group(1)))
            return HTTPStatus.ACCEPTED, record.model_dump(mode="json")

        match = re.fullmatch(r"/api/batches/([^/]+)/agent", path)
        if match:
            settings = ModelSettings.model_validate(payload)
            record = self.service.start_agent(unquote(match.group(1)), settings)
            return HTTPStatus.ACCEPTED, record.model_dump(mode="json")

        match = re.fullmatch(r"/api/batches/([^/]+)/export", path)
        if match:
            record = self.service.start_export(
                unquote(match.group(1)), str(payload.get("export_type") or "")
            )
            return HTTPStatus.ACCEPTED, record.model_dump(mode="json")

        match = re.fullmatch(
            r"/api/batches/([^/]+)/reviews/([^/]+)/(approve|reject|reanalyze)", path
        )
        if match:
            action = ReviewAction(match.group(3))
            result = self.service.submit_review(
                unquote(match.group(1)),
                unquote(match.group(2)),
                action=action,
                reviewer=str(payload.get("reviewer") or ""),
                comment=(str(payload["comment"]) if payload.get("comment") else None),
                annotation_payload=(
                    payload.get("annotation")
                    if isinstance(payload.get("annotation"), dict)
                    else None
                ),
                error_types=[str(item) for item in payload.get("error_types", [])],
                target_views=[str(item) for item in payload.get("target_views", [])],
                start_seconds=(
                    float(payload["start_seconds"])
                    if payload.get("start_seconds") is not None
                    else None
                ),
                end_seconds=(
                    float(payload["end_seconds"])
                    if payload.get("end_seconds") is not None
                    else None
                ),
            )
            return HTTPStatus.OK, result
        return HTTPStatus.NOT_FOUND, {"error": "接口不存在"}


def serve_workbench(
    service: WorkbenchService,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> None:
    application = WorkbenchWebApplication(service)

    class Handler(BaseHTTPRequestHandler):
        server_version = "EDCAWorkbench/1.3"

        def _headers(self, status: int, content_type: str, length: int) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _send_json(self, status: int, payload: object) -> None:
            body = _json_bytes(payload)
            self._headers(status, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def _send_file(self, path: Path, *, download_name: str | None = None) -> None:
            size = path.stat().st_size
            start = 0
            end = max(size - 1, 0)
            status = HTTPStatus.OK
            range_header = self.headers.get("Range")
            if range_header and size:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if match:
                    if match.group(1):
                        start = int(match.group(1))
                    if match.group(2):
                        end = min(int(match.group(2)), size - 1)
                    if not match.group(1) and match.group(2):
                        suffix = int(match.group(2))
                        start = max(size - suffix, 0)
                        end = size - 1
                    if start > end or start >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    status = HTTPStatus.PARTIAL_CONTENT
            length = max(end - start + 1, 0)
            self.send_response(status)
            self.send_header("Content-Type", _content_type(path))
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, max-age=60")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{download_name}"'
                )
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _payload(self) -> dict[str, object]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("无效的 Content-Length") from exc
            if length > 2 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length) if length else b"{}"
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return value

        def _api_error(self, exc: Exception) -> None:
            if isinstance(exc, (EdcaError, ValidationError, ValueError, KeyError)):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"内部错误：{exc}"},
                )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/":
                    self._send_file(_STATIC_DIRECTORY / "index.html")
                    return
                if path.startswith("/assets/"):
                    name = path.removeprefix("/assets/")
                    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
                        raise ValueError("无效静态文件路径")
                    static_path = _STATIC_DIRECTORY / name
                    if not static_path.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "资源不存在"})
                    else:
                        self._send_file(static_path)
                    return
                match = re.fullmatch(
                    r"/api/batches/([^/]+)/media/([^/]+)/([^/]+)", path
                )
                if match:
                    media = service.media_path(
                        unquote(match.group(1)),
                        unquote(match.group(2)),
                        unquote(match.group(3)),
                    )
                    self._send_file(media)
                    return
                match = re.fullmatch(
                    r"/api/batches/([^/]+)/evidence/([^/]+)/([^/]+)", path
                )
                if match:
                    artifact = service.evidence_path(
                        unquote(match.group(1)),
                        unquote(match.group(2)),
                        unquote(match.group(3)),
                    )
                    self._send_file(artifact)
                    return
                match = re.fullmatch(
                    r"/api/batches/([^/]+)/downloads/([^/]+)", path
                )
                if match:
                    archive = service.download_path(
                        unquote(match.group(1)), unquote(match.group(2))
                    )
                    self._send_file(archive, download_name=archive.name)
                    return
                status, payload = application.get(path)
                self._send_json(status, payload)
            except Exception as exc:
                self._api_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            try:
                status, payload = application.post(urlparse(self.path).path, self._payload())
                self._send_json(status, payload)
            except Exception as exc:
                self._api_error(exc)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
