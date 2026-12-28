"""Google sign-in for invited people. No passwords are stored here."""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
import uuid
from functools import cache

from authlib.common.errors import AuthlibBaseError
from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Request
from starlette.responses import JSONResponse, RedirectResponse

from . import db
from .identity import COOKIE, account, hosted, public_url

log = logging.getLogger("circuit.accounts")
router = APIRouter(prefix="/api")
STAY_SIGNED_IN = 30 * 24 * 3600
GOOGLE = "https://accounts.google.com/.well-known/openid-configuration"


@cache
def google():
    oauth = OAuth()
    oauth.register("google", client_id=os.environ["CIRCUIT_GOOGLE_CLIENT_ID"], client_secret=os.environ["CIRCUIT_GOOGLE_CLIENT_SECRET"],
                   # Tests sign in through a stand-in for Google.
                   server_metadata_url=os.environ.get("CIRCUIT_OIDC_URL", GOOGLE),
                   client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"})
    return oauth.google


# ---- Storage ----------------------------------------------------------------------------

def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def tidy(email: str) -> str:
    return email.strip().lower()


def find(token: str | None) -> dict | None:
    """The account behind a sign-in cookie. Checks the invite every time, so removing one takes effect at once."""
    if not token:
        return None
    with db.connect() as c:
        row = c.execute("SELECT users.id, users.name, users.email FROM logins JOIN users ON users.id = logins.user_id "
                        "JOIN invites ON invites.email = users.email "
                        "WHERE logins.token_hash = ? AND logins.expires_at > unixepoch()", (_digest(token),)).fetchone()
    return dict(row) if row else None


def admit(subject: str, email: str, name: str) -> str | None:
    """Create or refresh an invited person's account and start a sign-in. Returns the cookie's token."""
    email, token = tidy(email), secrets.token_urlsafe(32)
    with db.connect() as c:
        if not c.execute("SELECT 1 FROM invites WHERE email = ?", (email,)).fetchone():
            return None
        c.execute("INSERT INTO users (id, subject, email, name) VALUES (?, ?, ?, ?) "
                  "ON CONFLICT(subject) DO UPDATE SET email = excluded.email, name = excluded.name",
                  ("user-" + uuid.uuid4().hex, subject, email, name[:200]))
        person = c.execute("SELECT id FROM users WHERE subject = ?", (subject,)).fetchone()[0]
        c.execute("DELETE FROM logins WHERE expires_at <= unixepoch()")
        c.execute("INSERT INTO logins (token_hash, user_id, expires_at) VALUES (?, ?, unixepoch() + ?)",
                  (_digest(token), person, STAY_SIGNED_IN))
    return token


# ---- Routes -----------------------------------------------------------------------------

@router.get("/me")
def me():
    """The page asks this first, to learn whether it needs a sign-in screen."""
    return {"hosted": hosted(), "user": account()}


@router.get("/auth/login")
async def login(request: Request):
    if not hosted():
        return RedirectResponse("/")
    try:
        return await google().authorize_redirect(request, public_url() + "/api/auth/callback", prompt="select_account")
    except Exception:
        log.exception("Could not reach Google")
        return RedirectResponse("/?sign-in=failed", 303)


@router.get("/auth/callback")
async def callback(request: Request):
    if not hosted():
        return RedirectResponse("/")
    try:
        # Checks the state, the signature, the audience, the expiry and the nonce.
        person = (await google().authorize_access_token(request))["userinfo"]
    except (AuthlibBaseError, KeyError) as error:
        log.warning("Sign-in failed: %s", error)
        return RedirectResponse("/?sign-in=failed", 303)
    except Exception:
        log.exception("Sign-in failed")
        return RedirectResponse("/?sign-in=failed", 303)
    token = None
    if person.get("email") and person.get("email_verified") is True:
        token = admit(person["sub"], person["email"], person.get("name") or person["email"])
    if token is None:
        return RedirectResponse("/?sign-in=not-invited", 303)
    response = RedirectResponse("/", 303)
    response.set_cookie(COOKIE, token, max_age=STAY_SIGNED_IN, secure=True, httponly=True, samesite="lax", path="/")
    return response


@router.post("/auth/logout")
def logout(request: Request):
    with db.connect() as c:
        c.execute("DELETE FROM logins WHERE token_hash = ?", (_digest(request.cookies.get(COOKIE, "")),))
    response = JSONResponse({"signed_out": True})
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="lax", path="/")
    return response
