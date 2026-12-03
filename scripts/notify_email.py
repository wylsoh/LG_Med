#!/usr/bin/env python3
"""Send a plain-text email via SMTP (Gmail app password supported).

Config (first match wins):
  1) CLI flags
  2) env: NOTIFY_EMAIL_TO, NOTIFY_SMTP_USER, NOTIFY_SMTP_PASS,
          NOTIFY_SMTP_HOST, NOTIFY_SMTP_PORT
  3) dotenv-like file: .notify_email.env (repo root) or $NOTIFY_EMAIL_ENV
"""
from __future__ import annotations

import argparse
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    env_path = Path(os.environ.get("NOTIFY_EMAIL_ENV", root / ".notify_email.env"))
    _load_dotenv(env_path)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--to", default=os.environ.get("NOTIFY_EMAIL_TO", ""))
    p.add_argument("--subject", required=True)
    p.add_argument("--body", default="")
    p.add_argument("--body-file", default="")
    p.add_argument("--user", default=os.environ.get("NOTIFY_SMTP_USER", ""))
    p.add_argument("--password", default=os.environ.get("NOTIFY_SMTP_PASS", ""))
    p.add_argument("--host", default=os.environ.get("NOTIFY_SMTP_HOST", "smtp.gmail.com"))
    p.add_argument("--port", type=int, default=int(os.environ.get("NOTIFY_SMTP_PORT", "587")))
    args = p.parse_args()

    body = args.body
    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8")

    missing = [n for n, v in [
        ("--to / NOTIFY_EMAIL_TO", args.to),
        ("--user / NOTIFY_SMTP_USER", args.user),
        ("--password / NOTIFY_SMTP_PASS", args.password),
    ] if not v]
    if missing:
        print("[notify_email] missing: " + ", ".join(missing), file=sys.stderr)
        print(f"[notify_email] write secrets to {env_path} (gitignored)", file=sys.stderr)
        return 2

    msg = EmailMessage()
    msg["From"] = args.user
    msg["To"] = args.to
    msg["Subject"] = args.subject
    msg.set_content(body or "(empty)")

    ctx = ssl.create_default_context()
    timeout = int(os.environ.get("NOTIFY_SMTP_TIMEOUT", "20"))
    try:
        if args.port == 465:
            with smtplib.SMTP_SSL(args.host, args.port, timeout=timeout, context=ctx) as s:
                s.login(args.user, args.password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(args.host, args.port, timeout=timeout) as s:
                s.starttls(context=ctx)
                s.login(args.user, args.password)
                s.send_message(msg)
    except OSError as e:
        print(f"[notify_email] SMTP failed ({args.host}:{args.port}): {e}", file=sys.stderr)
        return 3
    print(f"[notify_email] sent to {args.to}: {args.subject}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
