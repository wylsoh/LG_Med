#!/usr/bin/env python3
"""HTTPS notify fallbacks when AutoDL blocks SMTP.

Channels (any success → exit 0):
  1) GitHub Issue  (NOTIFY_GITHUB=1, token from GH_TOKEN / git-credentials)
  2) Resend API    (NOTIFY_RESEND_API_KEY) → email
  3) ntfy.sh       (NOTIFY_NTFY_TOPIC)     → push / browser
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _github_token() -> str:
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if tok:
        return tok
    cred = Path.home() / ".git-credentials"
    if not cred.is_file():
        return ""
    for line in cred.read_text(encoding="utf-8").splitlines():
        if "github.com" not in line:
            continue
        u = urllib.parse.urlparse(line.strip())
        if u.password:
            return urllib.parse.unquote(u.password)
    return ""


def _post_json(url: str, payload: dict, headers: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={**headers, "Content-Type": "application/json", "Accept": "application/vnd.github+json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        print(f"[notify_https] {url} -> {resp.status}")
        return json.loads(body) if body else {}


def _post_ntfy(topic: str, title: str, message: str) -> None:
    url = f"https://ntfy.sh/{topic}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers={"Title": title, "Priority": "high", "Tags": "checkered_flag"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        print(f"[notify_https] ntfy {topic} -> {resp.status}")


def _create_github_issue(repo: str, title: str, body: str, token: str, labels: list) -> str:
    payload = {"title": title, "body": body}
    if labels:
        payload["labels"] = labels
    data = _post_json(
        f"https://api.github.com/repos/{repo}/issues",
        payload,
        {"Authorization": f"Bearer {token}", "User-Agent": "LG_Med-notify"},
    )
    url = data.get("html_url", "")
    print(f"[notify_https] GitHub issue: {url}")
    return url


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    _load_dotenv(Path(os.environ.get("NOTIFY_EMAIL_ENV", root / ".notify_email.env")))

    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--body", default="")
    p.add_argument("--body-file", default="")
    args = p.parse_args()
    body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else args.body
    body = body or "(empty)"

    ok = False

    # 1) GitHub Issue → triggers GitHub email/web notifications
    if os.environ.get("NOTIFY_GITHUB", "1") not in ("0", "false", "no"):
        token = _github_token()
        repo = os.environ.get("NOTIFY_GITHUB_REPO", "wylsoh/LG_Med")
        labels = [x for x in os.environ.get("NOTIFY_GITHUB_LABELS", "").split(",") if x]
        if token:
            try:
                _create_github_issue(repo, args.subject, f"```\n{body}\n```", token, labels)
                ok = True
            except Exception as e:
                print(f"[notify_https] GitHub failed: {e}", file=sys.stderr)
        else:
            print("[notify_https] no GH_TOKEN / git-credentials; skip GitHub", file=sys.stderr)

    # 2) Resend email (optional)
    to = os.environ.get("NOTIFY_EMAIL_TO", "")
    resend_key = os.environ.get("NOTIFY_RESEND_API_KEY", "")
    from_addr = os.environ.get("NOTIFY_RESEND_FROM", "LG_Med <onboarding@resend.dev>")
    if resend_key and to:
        try:
            _post_json(
                "https://api.resend.com/emails",
                {"from": from_addr, "to": [to], "subject": args.subject, "text": body},
                {"Authorization": f"Bearer {resend_key}"},
            )
            ok = True
        except Exception as e:
            print(f"[notify_https] Resend failed: {e}", file=sys.stderr)

    # 3) ntfy push
    topic = os.environ.get("NOTIFY_NTFY_TOPIC", "")
    if topic and os.environ.get("NOTIFY_NTFY", "0") not in ("0", "false", "no"):
        try:
            _post_ntfy(topic, args.subject, body)
            ok = True
        except Exception as e:
            print(f"[notify_https] ntfy failed: {e}", file=sys.stderr)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
