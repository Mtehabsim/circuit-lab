"""Who is asking. Local mode trusts the browser's own ID. Hosted mode trusts only a signed-in account."""
from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import AfterValidator, StringConstraints
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse

COOKIE = "__Host-circuit"
BODY_LIMIT = 1_000_000
# Reachable without an account. Everything else under /api needs one.
OPEN_PATHS = {"/api/health", "/api/me", "/api/auth/login", "/api/auth/callback", "/api/auth/logout"}
_account: ContextVar[dict | None] = ContextVar("account", default=None)


def hosted() -> bool:
    return os.environ.get("CIRCUIT_HOSTED") == "1"


def public_url() -> str:
    return os.environ.get("CIRCUIT_PUBLIC_URL", "").rstrip("/")


def account() -> dict | None:
    return _account.get()


def owner(claimed: str) -> str:
    """The ID all saved work belongs to. On a shared server, whatever the browser claims is ignored."""
    if not hosted():
        return claimed
    person = _account.get()
    if person is None:
        raise ValueError("Sign in first.")
    return person["id"]


# Use this type for every session_id the API accepts. test_hosting.py checks that no route forgets.
Owner = Annotated[str, StringConstraints(min_length=1, max_length=80), AfterValidator(owner)]

SECURITY_HEADERS = [
    (b"content-security-policy", b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                                 b"font-src 'self' data:; worker-src 'self' blob:; connect-src 'self'; object-src 'none'; "
                                 b"base-uri 'none'; form-action 'self'; frame-ancestors 'none'"),
    (b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"), (b"referrer-policy", b"same-origin"),
    (b"strict-transport-security", b"max-age=31536000"),
]


class Gate:
    """Checks every request before any route runs. Does nothing in local mode."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not hosted():
            return await self.app(scope, receive, send)
        request = HTTPConnection(scope)
        path, seen = scope["path"], 0

        async def reply(message):
            if message["type"] == "http.response.start":
                extra = SECURITY_HEADERS + ([(b"cache-control", b"no-store")] if path.startswith("/api") else [])
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        async def bounded():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > BODY_LIMIT:
                raise HTTPException(413, "That is too large to send.")
            return message

        async def refuse(status, detail):
            await JSONResponse({"detail": detail}, status)(scope, receive, reply)

        if path.startswith("/api"):
            # Another website can make a browser send a request here, but cannot change its Origin.
            if scope["method"] not in ("GET", "HEAD") and request.headers.get("origin") != public_url():
                return await refuse(403, "This request came from another site.")
            from .accounts import find
            person = find(request.cookies.get(COOKIE))
            if person is None and path not in OPEN_PATHS:
                return await refuse(401, "Your session ended. Reload the page to sign in again. Your code is saved in this browser.")
            token = _account.set(person)
        else:
            token = _account.set(None)
        try:
            await self.app(scope, bounded, reply)
        finally:
            _account.reset(token)


def origin_is_valid() -> bool:
    parts = urlsplit(public_url())
    return parts.scheme == "https" and bool(parts.netloc) and not parts.path or public_url().startswith("http://localhost:")
