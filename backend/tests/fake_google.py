"""A stand-in for Google sign-in that signs real tokens. For tests only.

The code it accepts simply says who is signing in, so never point a real server at it.
Run it alone for hosted-journey.mjs:  uv run python tests/fake_google.py 8021
"""
import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from joserfc import jwt
from joserfc.jwk import RSAKey


class FakeGoogle:
    def __init__(self, port=0):
        key = RSAKey.generate_key(2048, {"kid": "test"})
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, value):
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply({"keys": [key.as_dict(private=False)]} if self.path == "/keys" else dict(
                    issuer=outer.url, authorization_endpoint=outer.url + "/authorize", token_endpoint=outer.url + "/token",
                    jwks_uri=outer.url + "/keys", id_token_signing_alg_values_supported=["RS256"]))

            def do_POST(self):
                form = parse_qs(self.rfile.read(int(self.headers["content-length"])).decode())
                person = json.loads(base64.urlsafe_b64decode(form["code"][0]))
                now = int(time.time())
                claims = {"iss": outer.url, "aud": "client", "iat": now, "exp": now + 600, "email_verified": True, **person}
                self.reply(dict(access_token="x", token_type="Bearer", expires_in=600,
                                id_token=jwt.encode({"alg": "RS256", "kid": "test"}, claims, key)))

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def code(email, **claims):
        person = {"sub": "google-" + email.lower(), "email": email, "name": email.split("@")[0].title(), **claims}
        return base64.urlsafe_b64encode(json.dumps(person).encode()).decode()


if __name__ == "__main__":
    print(FakeGoogle(int(sys.argv[1])).url, flush=True)
    threading.Event().wait()
