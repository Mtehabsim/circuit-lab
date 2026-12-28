"""Look after a hosted CircuitLab. Run inside backend:

    uv run python -m circuit_api.admin invite ada@example.com alan@example.com
    uv run python -m circuit_api.admin list
    uv run python -m circuit_api.admin uninvite ada@example.com
    uv run python -m circuit_api.admin delete ada@example.com
    uv run python -m circuit_api.admin backup /path/to/folder
"""
import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import db
from .accounts import tidy

OWNED = ("submissions", "runs", "drafts", "mission_milestones", "revealed_solutions", "machines", "experiments")


def invite(emails):
    for email in map(tidy, emails):
        name, _, domain = email.partition("@")
        if not name or "." not in domain or any(c.isspace() for c in email):
            raise SystemExit(f"{email!r} is not an email address. Nobody after it was invited.")
        with db.connect() as c:
            new = c.execute("INSERT OR IGNORE INTO invites (email) VALUES (?)", (email,)).rowcount
        print(f"{email} {'can now sign in' if new else 'was already invited'}")


def uninvite(emails):
    for email in map(tidy, emails):
        with db.connect() as c:
            gone = c.execute("DELETE FROM invites WHERE email = ?", (email,)).rowcount
            c.execute("DELETE FROM logins WHERE user_id IN (SELECT id FROM users WHERE email = ?)", (email,))
        print(f"{email} {'can no longer sign in. Their work is kept' if gone else 'was not invited'}")


def show(_=None):
    with db.connect() as c:
        rows = c.execute("SELECT invites.email, users.name, users.id, "
                         "(SELECT max(created_at) FROM runs WHERE session_id = users.id) AS last_run, "
                         "(SELECT count(*) FROM runs WHERE session_id = users.id) AS runs, "
                         "(SELECT count(DISTINCT challenge_id) FROM mission_milestones WHERE session_id = users.id AND passed) AS solved "
                         "FROM invites LEFT JOIN users ON users.email = invites.email ORDER BY invites.email").fetchall()
    for r in rows:
        print(f"{r['email']:<36} " + (f"{r['name']}, {r['runs']} runs, last {r['last_run'] or 'never'}, passed a step in {r['solved']} problems"
                                      if r["id"] else "has not signed in yet"))
    print(f"{len(rows)} invited")


def delete(emails):
    for email in map(tidy, emails):
        with db.connect() as c:
            people = [r[0] for r in c.execute("SELECT id FROM users WHERE email = ?", (email,))]
            for person in people:
                for table in OWNED:
                    c.execute(f"DELETE FROM {table} WHERE session_id = ?", (person,))
                c.execute("DELETE FROM users WHERE id = ?", (person,))
            c.execute("DELETE FROM invites WHERE email = ?", (email,))
        print(f"{email}: account, code and progress deleted" if people else f"{email}: no account, invite removed if there was one")
    if emails:
        print("Backups made earlier still contain this data.")


def backup(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"circuit-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.sqlite3"
    # SQLite copies a consistent snapshot while the server keeps running.
    source, copy = db.connect(), sqlite3.connect(target)
    try:
        source.backup(copy)
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise SystemExit("The backup is damaged. Do not rely on it.")
    finally:
        copy.close()
        source.close()
    target.chmod(0o600)
    print(target)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="circuit_api.admin", description="Look after a hosted CircuitLab.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("invite", "let people sign in"), ("uninvite", "sign people out and keep their work"),
                       ("delete", "remove people and everything they made")):
        commands.add_parser(name, help=text).add_argument("emails", nargs="+")
    commands.add_parser("list", help="show who is invited and what they have done")
    commands.add_parser("backup", help="copy the database into a folder").add_argument("folder")
    args = parser.parse_args(argv)
    db.initialize()
    if args.command == "backup":
        backup(args.folder)
    elif args.command == "list":
        show()
    else:
        dict(invite=invite, uninvite=uninvite, delete=delete)[args.command](args.emails)


if __name__ == "__main__":
    main(sys.argv[1:])
