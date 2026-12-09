"""
em_routes_intercom.py — HTTP API for full-duplex EchoMuse intercom
==================================================================

Routes:
  POST /api/intercom/start   {"origin": "<device_id|label>", "targets": "all" | ["Kitchen"]}
  POST /api/intercom/drop    {"device": "<device_id|label>"}
  POST /api/intercom/stop    {}
  GET  /api/intercom/status  -> active session + connected rooms

Authentication:
  Accepts EITHER a standard EchoMuse admin session (via HA Ingress / dashboard)
  OR a host-loopback (`127.0.0.1` / `::1`) request bearing `Authorization: Bearer <token>`
  matching `ECHOMUSE_INTERCOM_TOKEN` or `/data/intercom.token` (auto-created with 0600).
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets

from aiohttp import web

import em_auth as auth
import em_db as db
import em_http
import em_intercom
import em_state

log = logging.getLogger("echomuse.intercom")

_TOKEN_PATH = os.environ.get("ECHOMUSE_INTERCOM_TOKEN_PATH", "/data/intercom.token")
_cached_token: str | None = None


def get_or_create_token() -> str:
    """Return the local intercom bearer token, creating /data/intercom.token (0600) if missing."""
    global _cached_token
    if env_tok := (os.environ.get("ECHOMUSE_INTERCOM_TOKEN") or "").strip():
        return env_tok
    if _cached_token:
        return _cached_token
    if os.path.isfile(_TOKEN_PATH):
        try:
            tok = open(_TOKEN_PATH, encoding="utf-8").read().strip()
            if tok:
                _cached_token = tok
                return tok
        except OSError as err:
            log.warning("[intercom] could not read %s: %s", _TOKEN_PATH, err)
    tok = secrets.token_urlsafe(32)
    try:
        os.makedirs(os.path.dirname(_TOKEN_PATH) or ".", exist_ok=True)
        fd = os.open(_TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(tok + "\n")
        log.info("[intercom] generated local bearer token at %s", _TOKEN_PATH)
    except OSError as err:
        log.warning("[intercom] could not persist %s: %s", _TOKEN_PATH, err)
    _cached_token = tok
    return tok


async def _authorize(request: web.Request) -> bool:
    """Allow either EchoMuse admin session OR loopback + valid bearer token."""
    if request.remote in ("127.0.0.1", "::1"):
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer "):
            supplied = auth_hdr[7:].strip()
            expected = get_or_create_token()
            if supplied and hmac.compare_digest(supplied, expected):
                return True
    user = await auth.resolve_session(request)
    return bool(user and user.get("role") == "admin")


def _connected_rooms() -> list[dict[str, str]]:
    labels = {
        row["device_id"]: (row["label"] or row["device_id"])
        for row in db.get_all_devices()
    }
    return [
        {"device_id": did, "label": labels.get(did, did)}
        for did in em_state.devices.keys()
    ]


async def _handle_status(request: web.Request) -> web.Response:
    if not await _authorize(request):
        return em_http.error("forbidden", "Intercom authorization required", 403)
    labels = {
        row["device_id"]: (row["label"] or row["device_id"])
        for row in db.get_all_devices()
    }
    data = em_intercom.manager().status(labels=labels)
    data["rooms"] = _connected_rooms()
    return em_http.ok(data)


async def _handle_start(request: web.Request) -> web.Response:
    if not await _authorize(request):
        return em_http.error("forbidden", "Intercom authorization required", 403)
    body = await em_http.json_body(request)
    origin = body.get("origin")
    targets = body.get("targets", "all")
    wait_for_origin_turn = bool(body.get("wait_for_origin_turn", False))
    res = await em_intercom.start(
        origin=origin,
        targets=targets,
        wait_for_origin_turn=wait_for_origin_turn,
    )
    status = 200 if res.get("ok") else 409
    return web.json_response(res, status=status)


async def _handle_drop(request: web.Request) -> web.Response:
    if not await _authorize(request):
        return em_http.error("forbidden", "Intercom authorization required", 403)
    body = await em_http.json_body(request)
    device_ref = str(body.get("device") or "").strip()
    if not device_ref:
        return em_http.error("bad_request", "Missing 'device'", 400)
    res = await em_intercom.drop_device(device_ref, reason="api_drop")
    status = 200 if res.get("ok") else 404
    return web.json_response(res, status=status)


async def _handle_stop(request: web.Request) -> web.Response:
    if not await _authorize(request):
        return em_http.error("forbidden", "Intercom authorization required", 403)
    res = await em_intercom.stop(reason="api_stop")
    return em_http.ok(res)


def register(app: web.Application) -> None:
    get_or_create_token()
    app.router.add_get("/api/intercom/status", _handle_status)
    app.router.add_post("/api/intercom/start", _handle_start)
    app.router.add_post("/api/intercom/drop", _handle_drop)
    app.router.add_post("/api/intercom/stop", _handle_stop)
