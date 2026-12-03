"""Small localhost review UI built on the standard library."""

from __future__ import annotations

import html
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from edca.agent import SemanticAnnotation
from edca.agent.models import ReanalysisErrorType, ReanalysisFeedback, TimeInterval
from edca.errors import ReviewError
from edca.review.models import ReviewAction, ReviewQueueItem
from edca.review.service import ReviewService


def render_review_page(
    queue: list[ReviewQueueItem],
    *,
    message: str | None = None,
) -> str:
    cards = []
    for item in queue:
        images = "".join(
            (
                "<figure>"
                f'<img src="/artifact?path={quote(uri)}" alt="{html.escape(view)}">'
                f"<figcaption>{html.escape(view)}</figcaption>"
                "</figure>"
            )
            for view, uri in item.contact_sheets.items()
        )
        proposal = (
            json.dumps(item.proposal.model_dump(mode="json"), ensure_ascii=False, indent=2)
            if item.proposal
            else "{}"
        )
        reasons = ", ".join(item.review_reasons) or "none"
        views = ", ".join(item.available_views)
        cards.append(
            f"""
<section class="card">
  <h2>{html.escape(item.episode_id)}</h2>
  <p>Status: <b>{html.escape(item.current_status)}</b> ·
     Priority: <b>{html.escape(item.review_priority or "unknown")}</b></p>
  <p>Reasons: <code>{html.escape(reasons)}</code></p>
  <p>Evidence round: <b>{item.evidence_round}</b> ·
     Views: <code>{html.escape(views)}</code></p>
  <div class="images">{images}</div>
  <form method="post" action="/submit">
    <input type="hidden" name="episode_id" value="{html.escape(item.episode_id)}">
    <label>Reviewer <input name="reviewer" required></label>
    <label>Comment <input name="comment"></label>
    <fieldset>
      <legend>Reanalysis feedback (used only by “Request reanalysis”)</legend>
      <label>Error types
        <select name="error_type" multiple size="6">
          <option value="outcome">Outcome</option>
          <option value="object">Object</option>
          <option value="phase_boundary">Phase boundary</option>
          <option value="task_description">Task description</option>
          <option value="occlusion">Occlusion</option>
          <option value="other">Other</option>
        </select>
      </label>
      <label>Target views (comma separated)
        <input name="target_views" placeholder="{html.escape(views)}">
      </label>
      <label>Suspect interval (seconds)
        <input name="start_seconds" type="number" min="0" step="0.01" placeholder="start">
        <input name="end_seconds" type="number" min="0" step="0.01" placeholder="end">
      </label>
    </fieldset>
    <label>Annotation JSON
      <textarea name="annotation_json" rows="24">{html.escape(proposal)}</textarea>
    </label>
    <div class="actions">
      <button name="action" value="approve">Approve / save edits</button>
      <button name="action" value="reanalyze">Request reanalysis</button>
      <button class="danger" name="action" value="reject">Reject</button>
    </div>
  </form>
</section>"""
        )
    banner = f'<p class="message">{html.escape(message)}</p>' if message else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EDCA Review Queue</title>
<style>
body {{ font-family: system-ui,sans-serif; margin: 24px; background:#f5f6f8; color:#17202a; }}
.card {{ background:white; padding:20px; margin:20px 0; border-radius:12px;
         box-shadow:0 2px 12px #0001; }}
.images {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:12px; }}
figure {{ margin:0; }} img {{ width:100%; border-radius:6px; }} figcaption {{ font-size:12px; }}
label {{ display:block; margin:12px 0; }} input {{ min-width:220px; }}
fieldset {{ margin:14px 0; border:1px solid #ccd2d8; border-radius:8px; }}
textarea {{ width:100%; font-family:ui-monospace,monospace; box-sizing:border-box; }}
button {{ padding:9px 14px; margin-right:8px; }} .danger {{ color:#a00; }}
.message {{ padding:10px; background:#e7f5ea; }} code {{ overflow-wrap:anywhere; }}
</style>
</head>
<body>
<h1>EDCA semantic review</h1>
<p>Model outputs are proposals. Approval is the only action that grants C2.</p>
{banner}
{"".join(cards) or "<p>No semantic review items.</p>"}
</body>
</html>"""


class ReviewWebApplication:
    def __init__(self, service: ReviewService) -> None:
        self.service = service

    def page(self, message: str | None = None) -> bytes:
        return render_review_page(self.service.queue(), message=message).encode()

    def allowed_artifacts(self) -> set[Path]:
        return {
            Path(uri).resolve()
            for item in self.service.queue()
            for uri in item.contact_sheets.values()
        }

    def submit(self, body: bytes) -> str:
        fields = parse_qs(body.decode(), keep_blank_values=True)

        def value(name: str) -> str:
            return fields.get(name, [""])[0]

        try:
            action = ReviewAction(value("action"))
        except ValueError as exc:
            raise ReviewError("invalid review action") from exc
        annotation = None
        feedback = None
        if action == ReviewAction.APPROVE:
            try:
                annotation = SemanticAnnotation.model_validate_json(value("annotation_json"))
            except ValueError as exc:
                raise ReviewError(f"annotation JSON is invalid: {exc}") from exc
        elif action == ReviewAction.REANALYZE:
            start = value("start_seconds")
            end = value("end_seconds")
            if bool(start) != bool(end):
                raise ReviewError("reanalysis interval requires both start and end")
            try:
                interval = (
                    TimeInterval(start_seconds=float(start), end_seconds=float(end))
                    if start and end
                    else None
                )
                feedback = ReanalysisFeedback(
                    error_types=[
                        ReanalysisErrorType(item)
                        for item in fields.get("error_type", [])
                        if item
                    ],
                    target_views=[
                        item.strip()
                        for item in value("target_views").split(",")
                        if item.strip()
                    ],
                    interval=interval,
                    comment=value("comment") or None,
                )
            except ValueError as exc:
                raise ReviewError(f"reanalysis feedback is invalid: {exc}") from exc
        _, record = self.service.submit(
            value("episode_id"),
            action=action,
            reviewer=value("reviewer"),
            annotation=annotation,
            comment=value("comment") or None,
            reanalysis_feedback=feedback,
        )
        return f"Saved {record.action.value} as {record.record_id}"


def serve_review_ui(
    service: ReviewService,
    *,
    host: str,
    port: int,
) -> None:
    application = ReviewWebApplication(service)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(HTTPStatus.OK, application.page(), "text/html; charset=utf-8")
                return
            if parsed.path == "/artifact":
                query = parse_qs(parsed.query)
                candidate = Path(query.get("path", [""])[0]).resolve()
                if candidate not in application.allowed_artifacts() or not candidate.is_file():
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                    return
                body = candidate.read_bytes()
                content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
                self._send(HTTPStatus.OK, body, content_type)
                return
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/submit":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                message = application.submit(self.rfile.read(length))
                self._send(
                    HTTPStatus.OK,
                    application.page(message),
                    "text/html; charset=utf-8",
                )
            except ReviewError as exc:
                self._send(
                    HTTPStatus.BAD_REQUEST,
                    application.page(str(exc)),
                    "text/html; charset=utf-8",
                )

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
