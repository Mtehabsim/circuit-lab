"""Accounts, invites, fair use and the separation between people. The sandbox has its own tests."""
import inspect
import json
import os
import threading
import time
import typing
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from fake_google import FakeGoogle
from circuit_api import accounts, admin, db, identity, investigation_api, kernel, limits, main, runner, sandbox

URL = "https://lab.example"


def sign_in(google, client, email, **changes):
    sent = client.get("/api/auth/login", follow_redirects=False)
    query = {k: v[0] for k, v in parse_qs(urlsplit(sent.headers["location"]).query).items()}
    assert query["redirect_uri"] == URL + "/api/auth/callback" and query["code_challenge_method"] == "S256"
    code = google.code(email, **{"nonce": query["nonce"], **changes})
    return client.get("/api/auth/callback?" + urlencode(dict(code=code, state=query["state"])), follow_redirects=False)


@pytest.fixture(scope="module")
def google():
    server = FakeGoogle()
    yield server
    server.server.shutdown()


@pytest.fixture
def lab(tmp_path, monkeypatch, google):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "hosted.sqlite3")
    for key, value in dict(CIRCUIT_HOSTED="1", CIRCUIT_SANDBOX="local", CIRCUIT_SANDBOX_SPARES="0", CIRCUIT_PUBLIC_URL=URL, CIRCUIT_GOOGLE_CLIENT_ID="client",
                           CIRCUIT_GOOGLE_CLIENT_SECRET="secret", CIRCUIT_OIDC_URL=google.url + "/config").items():
        monkeypatch.setenv(key, value)
    accounts.google.cache_clear()
    limits._recent.clear()
    limits._busy.clear()
    monkeypatch.setattr(limits, "_slots", {})
    # The real check starts a container. test_sandbox.py covers it.
    monkeypatch.setattr(main, "ready_to_host", lambda: None)
    clients = []

    def visitor():
        client = TestClient(main.app, base_url=URL, headers={"origin": URL})
        clients.append(client.__enter__())
        return client

    def member(email):
        admin.invite([email])
        client = visitor()
        assert sign_in(google, client, email).headers["location"] == "/"
        return client

    db.initialize()
    yield type("Lab", (), dict(visitor=staticmethod(visitor), member=staticmethod(member)))
    for client in clients:
        client.__exit__(None, None, None)
    accounts.google.cache_clear()


def test_local_mode_needs_no_account(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "local.sqlite3")
    with TestClient(main.app) as client:
        assert client.get("/api/me").json() == {"hosted": False, "user": None}
        assert client.get("/api/challenges", params={"session_id": "me"}).status_code == 200


def test_only_invited_and_verified_people_get_in(lab, google):
    stranger = lab.visitor()
    assert sign_in(google, stranger, "eve@example.com").headers["location"] == "/?sign-in=not-invited"
    assert stranger.get("/api/me").json() == {"hosted": True, "user": None}
    admin.invite(["Ada@Example.com"])
    ada = lab.visitor()
    assert "not-invited" in sign_in(google, ada, "ada@example.com", email_verified=False).headers["location"]
    response = sign_in(google, ada, "ADA@example.com")
    cookie = response.headers["set-cookie"]
    assert all(x in cookie for x in ("__Host-circuit=", "HttpOnly", "Secure", "SameSite=lax", "Path=/"))
    assert ada.get("/api/me").json()["user"]["email"] == "ada@example.com"
    # The database never holds a usable cookie.
    with db.connect() as c:
        assert c.execute("SELECT token_hash FROM logins").fetchone()[0] not in cookie


@pytest.mark.parametrize("change", [dict(aud="someone-else"), dict(nonce="other"), dict(iss="https://evil.example"), dict(exp=1)])
def test_forged_google_answers_are_refused(lab, google, change):
    admin.invite(["ada@example.com"])
    ada = lab.visitor()
    assert sign_in(google, ada, "ada@example.com", **change).headers["location"] == "/?sign-in=failed"
    assert ada.get("/api/me").json()["user"] is None


def test_a_sign_in_started_elsewhere_is_refused(lab):
    answer = lab.visitor().get("/api/auth/callback?code=code&state=made-up", follow_redirects=False)
    assert answer.headers["location"] == "/?sign-in=failed"


def test_signing_out_and_removing_an_invite_end_access_at_once(lab):
    ada, alan = lab.member("ada@example.com"), lab.member("alan@example.com")
    stolen = ada.cookies["__Host-circuit"]
    assert ada.post("/api/auth/logout").status_code == 200
    ada.cookies.set("__Host-circuit", stolen, domain="lab.example")
    assert ada.get("/api/challenges").status_code == 401
    assert alan.get("/api/challenges").status_code == 200
    admin.uninvite(["alan@example.com"])
    assert alan.get("/api/challenges").status_code == 401


def endpoints():
    """Every API route, found through the published description so new ones are included."""
    from fastapi.openapi.utils import get_openapi
    spec = get_openapi(title="x", version="1", routes=main.app.routes)
    return [(method.upper(), path) for path, item in spec["paths"].items() for method in item]


def test_every_route_needs_an_account(lab):
    visitor, tested = lab.visitor(), 0
    for method, path in endpoints():
        if path in identity.OPEN_PATHS:
            continue
        tested += 1
        assert visitor.request(method, path.replace("{", "").replace("}", ""), json={}).status_code == 401, path
    assert tested >= 18


def test_every_session_id_is_replaced_by_the_account(lab):
    """A route that takes session_id as plain text would trust the browser. None may."""
    ada = lab.member("ada@example.com")
    person = ada.get("/api/me").json()["user"]["id"]

    def owner_fields(annotation):
        if inspect.isclass(annotation) and hasattr(annotation, "model_fields"):
            return [f for name, f in annotation.model_fields.items() if name == "session_id"]
        return []
    token = identity._account.set({"id": person})
    try:
        checked = 0
        for module in (main, investigation_api):
            for name, function in inspect.getmembers(module, inspect.isfunction):
                if function.__module__ != module.__name__ or name.startswith("_"):
                    continue
                source = inspect.getsource(function)
                if not source.startswith("@"):
                    continue
                hints = typing.get_type_hints(function, include_extras=True)
                if "session_id" in hints:
                    checked += 1
                    assert TypeAdapter(hints["session_id"]).validate_python("someone-else") == person, name
                for hint in hints.values():
                    for field in owner_fields(hint):
                        checked += 1
                        assert TypeAdapter(typing.Annotated[field.annotation, *field.metadata]).validate_python("someone-else") == person, name
        assert checked >= 15
    finally:
        identity._account.reset(token)


def test_people_cannot_reach_each_others_work(lab, monkeypatch):
    ada, alan = lab.member("ada@example.com"), lab.member("alan@example.com")
    adas = ada.get("/api/me").json()["user"]["id"]
    monkeypatch.setattr(main, "run_code", lambda *a, **k: {"status": "complete", "submission": {}, "stdout": "private"})
    job = dict(challenge_id="previous-token", session_id="ignored", source="secret = 1")
    run = ada.post("/api/runs", json=job).json()["run_id"]
    draft = f"/api/sessions/{adas}/drafts/previous-token"
    assert ada.put(draft, json=dict(session_id=adas, source="ada wrote this")).json()["saved"]

    assert alan.get(f"/api/runs/{run}", params={"session_id": adas}).status_code == 404
    assert alan.post("/api/submissions", json=dict(run_id=run, session_id=adas)).status_code == 404
    assert alan.get(f"/api/sessions/{adas}/runs").json() == []
    assert alan.get(f"/api/sessions/{adas}/submissions").json() == []
    assert alan.get(draft).json() == {"source": None}
    # Writing to her address changes only his own work.
    alan.put(draft, json=dict(session_id=adas, source="alan was here"))
    alan.post("/api/missions/previous-token/reveal", json=dict(session_id=adas))
    assert ada.get(draft).json()["source"] == "ada wrote this"
    assert not ada.get("/api/missions/previous-token/progress", params={"session_id": adas}).json()["solution_revealed"]
    state = {p["id"]: p["progress"] for p in ada.get("/api/challenges", params={"session_id": "x"}).json()}
    assert state["previous-token"] == "In progress"
    # The same account on another device sees the same work.
    assert [r["source"] for r in ada.get("/api/sessions/anything/runs").json()] == ["secret = 1"]


def test_other_sites_cannot_act_for_a_signed_in_person(lab):
    ada = lab.member("ada@example.com")
    for origin in ("https://evil.example", "null", "", URL + ".evil.example"):
        assert ada.post("/api/missions/previous-token/reveal", json=dict(session_id="x"), headers={"origin": origin}).status_code == 403


def test_large_requests_and_headers(lab):
    ada = lab.member("ada@example.com")
    big = ada.post("/api/investigation/commit", json=dict(session_id="x", source="x", claim={"a": "b" * 1_100_000}))
    assert big.status_code == 413
    headers = ada.get("/api/me").headers
    assert "frame-ancestors 'none'" in headers["content-security-policy"] and headers["cache-control"] == "no-store"


def test_fair_use(lab, monkeypatch):
    ada, alan = lab.member("ada@example.com"), lab.member("alan@example.com")
    release, started = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        release.wait(10)
        return {"status": "complete", "submission": {}, "stdout": ""}
    monkeypatch.setattr(main, "run_code", slow)
    job = dict(challenge_id="previous-token", session_id="x", source="pass")
    with ThreadPoolExecutor() as pool:
        first = pool.submit(ada.post, "/api/runs", json=job)
        assert started.wait(5)
        second = ada.post("/api/runs", json=job)
        assert second.status_code == 429 and "still going" in second.json()["detail"]
        release.set()
        assert first.result().status_code == 200
    codes = [ada.post("/api/runs", json=job).status_code for _ in range(31)]
    assert codes.count(200) == 29 and codes[-1] == 429
    assert alan.post("/api/runs", json=job).status_code == 200  # One person's limit is not another's.


def test_one_notebook_each_and_a_clear_message_when_full(monkeypatch):
    class Fake:
        def __init__(self, item):
            self.lock, self.used, self.expires, self.closed = threading.Lock(), time.monotonic(), None, False
            self.number, self.notebook = 0, None

        def execute(self, source, timeout, **request):
            self.number += 1
            return {"stdout": source}

        def close(self):
            self.closed = True
    monkeypatch.setenv("CIRCUIT_HOSTED", "1")
    monkeypatch.setenv("CIRCUIT_MAX_NOTEBOOKS", "2")
    monkeypatch.setattr(kernel, "Kernel", Fake)
    monkeypatch.setattr(kernel, "_registry", {})
    try:
        kernel.run_cell(("ada", 1), {}, "x")
        first = kernel._registry["ada", 1]
        moved = kernel.run_cell(("ada", 2), {}, "x")
        assert first.closed and "closed your other one" in moved["notice"] and list(kernel._registry) == [("ada", 2)]
        assert "notice" not in kernel.run_cell(("ada", 2), {}, "y")
        kernel.run_cell(("alan", 1), {}, "x")
        with pytest.raises(runner.RunnerUnavailable, match="Every notebook on this server is in use"):
            kernel.run_cell(("grace", 1), {}, "x")
        kernel._registry["ada", 2].used -= kernel.SPARE_SECONDS + 1
        kernel.run_cell(("grace", 1), {}, "x")
        assert set(kernel._registry) == {("alan", 1), ("grace", 1)}
    finally:
        for item in kernel._registry.values():
            item.expires and item.expires.cancel()


def test_hosting_refuses_to_start_half_protected(monkeypatch):
    for key in list(os.environ):
        if key.startswith("CIRCUIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("CIRCUIT_HOSTED", "1")
    with pytest.raises(RuntimeError, match="CIRCUIT_GOOGLE_CLIENT_ID.*CIRCUIT_PUBLIC_URL"):
        main.ready_to_host()
    monkeypatch.setenv("CIRCUIT_GOOGLE_CLIENT_ID", "a")
    monkeypatch.setenv("CIRCUIT_GOOGLE_CLIENT_SECRET", "b")
    monkeypatch.setenv("CIRCUIT_PUBLIC_URL", URL)
    monkeypatch.setattr(main, "FRONTEND", main.FRONTEND.parent / "dist-for-test")
    monkeypatch.setattr(type(main.FRONTEND), "is_file", lambda self: True)
    with pytest.raises(RuntimeError, match="CIRCUIT_SANDBOX=docker"):
        main.ready_to_host()


def test_learner_processes_inherit_no_secrets(monkeypatch):
    monkeypatch.setenv("CIRCUIT_GOOGLE_CLIENT_SECRET", "hush")
    monkeypatch.setenv("DATABASE_PASSWORD", "hush")
    monkeypatch.setenv("CIRCUIT_SANDBOX_MEMORY", "1g")
    assert "hush" not in sandbox.clean_environment().values()
    assert "hush" not in sandbox.grader_environment().values()
    assert sandbox.grader_environment()["CIRCUIT_SANDBOX_MEMORY"] == "1g"


def test_results_written_by_learner_code_are_checked():
    clean = runner.public_result(dict(stdout="hi", error=None, status="complete", provenance={"machine": "fake"}, grade={"passed": True},
                                      submission=[], artifacts=[{"name": "a", "data": "x", "mime_type": "text/html"}, "junk"], events={}))
    assert clean == dict(status="complete", stdout="hi", stderr="", artifacts=[{"name": "a", "mime_type": "image/png", "data": "x"}])
    for bad in ('[1]', '{"a": NaN}', "[" * 100_000, "nonsense", '{"a": [' + "[]," * 1_500_000 + "1]}"):
        with pytest.raises(ValueError):
            runner.parse_result(bad)
    json.dumps(runner.parse_result('{"stdout": "\\ud800"}'), ensure_ascii=False).encode()


def test_old_output_is_trimmed_but_code_claims_and_grades_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "trim.sqlite3")
    db.initialize()
    for i in range(6):
        db.create_run(f"r{i}", "ada", "previous-token", f"code {i}")
        db.finish_run(f"r{i}", "complete", {"stdout": "x" * 1000, "submission": {"head": [0, 1]}, "grade": {"passed": True}})
    db.save_submission("s", "r0", "previous-token", "ada", {}, 1, {})
    for limit in (dict(keep=2), dict(budget=2500)):
        db.trim_runs("ada", **limit)
        runs = {r["run_id"]: r for r in db.list_runs("ada")}
        assert {key for key, r in runs.items() if r["result"] and "stdout" in r["result"]} == {"r4", "r5"}
        assert runs["r0"]["result"] == {"submission": {"head": [0, 1]}, "grade": {"passed": True}, "trimmed": 1}
        assert len({r["source"] for r in runs.values()}) == 6
    db.trim_runs("ada", budget=1)
    assert db.get_run("r5")["result"]["stdout"]  # The newest is always kept.


def test_a_full_account_cannot_write_more(lab, monkeypatch):
    monkeypatch.setattr(main, "run_code", lambda *a, **k: {"status": "complete", "submission": {}, "stdout": ""})
    ada, alan = lab.member("ada@example.com"), lab.member("alan@example.com")
    job = dict(challenge_id="previous-token", session_id="x", source="#" * 5000)
    monkeypatch.setattr(limits, "STORAGE", 4000)
    assert ada.post("/api/runs", json=job).status_code == 200
    assert ada.post("/api/runs", json=job).status_code == 507
    assert alan.post("/api/runs", json=job).status_code == 200


def test_oversized_results_are_cut():
    result = runner.public_result(dict(stdout="x" * 500_000, stderr="y" * 500_000, submission={"a": "b" * 200_000}))
    assert len(result["stdout"]) == len(result["stderr"]) == runner.TEXT_LIMIT
    assert "submission" not in result and result["status"] == "error"


def test_recorded_trials_from_learner_code_are_checked_again():
    import torch
    from circuit_api import investigation as lab_rules
    good = lambda **k: {"trials": [{"arms": [{"text": "ABCBA", "donor": "ABDBA", "edits": [["head_out", 0, torch.zeros(4, 7, 8)]], **k}] * 2}],
                        "repeats": [], "tries": 1}
    again = lab_rules.unpack(json.loads(json.dumps(lab_rules.pack(good()))))
    assert torch.equal(lab_rules.check_recorded(again, 60, 8)["trials"][0]["arms"][0]["edits"][0][2], torch.zeros(4, 7, 8))
    stretch = [torch.zeros(100_000, 1, 1), torch.ones(1, 100_000, 1, dtype=torch.bool)]
    for bad in (good(text="Z" * 5), good(text="A" * 5000), good(donor=["A"]), good(edits=[]), good(edits=[["head_out", 0, *stretch]]),
                good(edits=[["os", 0, torch.zeros(1)]]), good(edits=[["head_out", True, torch.zeros(1)]]), good(extra=1),
                {**good(), "trials": good()["trials"] * 61}, {**good(), "tries": "1"}):
        with pytest.raises(ValueError):
            lab_rules.check_recorded(bad, 60, 8)
    for bad in ({"tensor": "AAAA", "dtype": "torch.float32", "shape": [10**9]}, {"tensor": "", "dtype": "torch.bool", "shape": [0]}):
        with pytest.raises(ValueError):
            lab_rules.unpack(bad)
    # Nothing is stretched even if a mismatched edit reaches the measurement.
    model = lab_rules.load_checkpoint(runner._ensure_checkpoint("palindrome-trained"))
    with pytest.raises(lab_rules.Invalid, match="must keep shape"):
        lab_rules.measure(model, {"text": "ABCBA", "donor": None, "edits": [["head_out", 0, *stretch]]})


def test_admin_deletes_everything_and_backs_up(lab, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(main, "run_code", lambda *a, **k: {"status": "complete", "submission": {}, "stdout": ""})
    ada, alan = lab.member("ada@example.com"), lab.member("alan@example.com")
    for client in (ada, alan):
        client.post("/api/runs", json=dict(challenge_id="previous-token", session_id="x", source="pass"))
        client.get("/api/investigation", params={"session_id": "x"})
        client.put("/api/sessions/x/drafts/previous-token", json=dict(session_id="x", source="mine"))
    admin.main(["backup", str(tmp_path / "copies")])
    assert len(list((tmp_path / "copies").glob("circuit-*.sqlite3"))) == 1
    mine = ada.get("/api/me").json()["user"]["id"]
    admin.main(["delete", "ada@example.com"])
    with db.connect() as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            assert mine not in str([tuple(r) for r in c.execute(f"SELECT * FROM {table}")]), table
        # A new table that stores people's work must be added to db.OWNED.
        owned = {t for t in tables if "session_id" in [r[1] for r in c.execute(f"PRAGMA table_info({t})")]}
    assert owned == set(db.OWNED)
    assert ada.get("/api/challenges").status_code == 401
    assert len(alan.get("/api/sessions/x/runs").json()) == 1
    admin.main(["list"])
    assert "alan@example.com" in capsys.readouterr().out
