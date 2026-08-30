"""Create or update an officer account.

    python scripts/create_officer.py --badge KA-INSP-4471 --name "A. Raghunathan" \
        --rank "Insp." --station "Bengaluru City" --state Karnataka

    python scripts/create_officer.py --badge KA-INSP-4471 --reset-password
    python scripts/create_officer.py --list
    python scripts/create_officer.py --badge KA-INSP-4471 --disable

The password is read from a prompt, never from an argument: anything typed on a
command line lands in shell history and in the process table where other users
on the machine can read it. Omit --password-stdin and you will be asked.
"""
from __future__ import annotations

import argparse
import getpass
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select                                # noqa: E402

from app.core.auth import ROLES, hash_password              # noqa: E402
from app.db.models import Officer                            # noqa: E402
from app.db.session import SessionLocal, init_db             # noqa: E402

MIN_LENGTH = 8


def read_password(from_stdin: bool, generate: bool) -> str:
    if generate:
        password = secrets.token_urlsafe(12)
        print(f"\nGenerated password: {password}")
        print("Copy it now — it is not stored anywhere in recoverable form.\n")
        return password
    if from_stdin:
        return sys.stdin.readline().rstrip("\n")

    while True:
        first = getpass.getpass("Password: ")
        if len(first) < MIN_LENGTH:
            print(f"At least {MIN_LENGTH} characters, please.")
            continue
        if first != getpass.getpass("Confirm : "):
            print("Those do not match.")
            continue
        return first


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--badge")
    parser.add_argument("--name")
    parser.add_argument("--rank")
    parser.add_argument("--station")
    parser.add_argument("--state")
    parser.add_argument("--role", choices=ROLES, default="inspector")
    parser.add_argument("--password-stdin", action="store_true",
                        help="read the password from stdin instead of prompting")
    parser.add_argument("--generate-password", action="store_true")
    parser.add_argument("--reset-password", action="store_true")
    parser.add_argument("--disable", action="store_true")
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    init_db()

    with SessionLocal() as db:
        if args.list:
            officers = db.scalars(select(Officer).order_by(Officer.badge)).all()
            if not officers:
                print("No officer accounts exist. Create one with --badge and --name.")
                return 0
            print(f"{'BADGE':<18} {'NAME':<28} {'ROLE':<12} ACTIVE  LAST LOGIN")
            for o in officers:
                last = o.last_login_at.strftime("%Y-%m-%d %H:%M") if o.last_login_at else "never"
                print(f"{o.badge:<18} {o.display_name:<28} {o.role:<12} "
                      f"{'yes' if o.active else 'no ':<7} {last}")
            return 0

        if not args.badge:
            parser.error("--badge is required (or use --list)")

        officer = db.scalar(select(Officer).where(Officer.badge == args.badge))

        if args.disable or args.enable:
            if not officer:
                print(f"No account with badge {args.badge}", file=sys.stderr)
                return 1
            officer.active = bool(args.enable)
            db.commit()
            print(f"{args.badge} is now {'active' if officer.active else 'disabled'}.")
            return 0

        if officer and not args.reset_password and not args.name:
            print(f"{args.badge} already exists. Use --reset-password, or pass "
                  f"--name to update the details.", file=sys.stderr)
            return 1

        if officer is None and not args.name:
            parser.error("--name is required when creating an account")

        password = None
        if officer is None or args.reset_password:
            password = read_password(args.password_stdin, args.generate_password)
            if len(password) < MIN_LENGTH:
                print(f"Password must be at least {MIN_LENGTH} characters.", file=sys.stderr)
                return 1

        if officer is None:
            officer = Officer(
                badge=args.badge.strip(), name=args.name.strip(),
                rank=args.rank, station=args.station, state=args.state,
                role=args.role, password_hash=hash_password(password),
            )
            db.add(officer)
            action = "created"
        else:
            if args.name:
                officer.name = args.name.strip()
            for field in ("rank", "station", "state"):
                value = getattr(args, field)
                if value:
                    setattr(officer, field, value)
            if args.role:
                officer.role = args.role
            if password:
                officer.password_hash = hash_password(password)
            action = "updated"

        db.commit()
        print(f"\n{action}: {officer.display_name} · {officer.badge} · {officer.role}")
        if officer.station:
            print(f"          {officer.station}"
                  + (f", {officer.state}" if officer.state else ""))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
