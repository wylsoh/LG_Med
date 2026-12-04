#!/usr/bin/env python3
"""Watch pending gran/hier runs; email a summary when all finish (or supervisor dies with all done)."""

from __future__ import annotations

import json
import os
import smtplib
import socket
import sys
import time
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"
LOG_DIR = ROOT / "outputs" / "matrix_logs"
SECRETS = Path(os.path.expanduser("~/.config/lg_med_notify.env"))
TARGET = [
    "gran_notext",
    "gran_natqty",
    "gran_loc",
    "gran_full",
    "hier",
    "hiercos",
]
POLL_SEC = int(os.environ.get("NOTIFY_POLL_SEC", "120"))
TO_ADDR = os.environ.get("NOTIFY_EMAIL", "foggywylsoh@gmail.com")


def load_secrets() -> dict:
    env = {}
    if SECRETS.is_file():
        for line in SECRETS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    # env overrides file
    for k in ("GMAIL_USER", "GMAIL_APP_PASSWORD", "NOTIFY_EMAIL", "SMTP_HOST", "SMTP_PORT"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def find_metrics(abbr: str):
    paths = sorted(RUNS.glob(f"*_{abbr}/eval/metrics.json")) + sorted(
        RUNS.glob(f"*_{abbr}_*/eval/metrics.json")
    )
    for p in paths:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            m = d.get("test_metrics") or {}
            if m.get("test_dice") is not None:
                return p, d
        except Exception:
            continue
    return None, None


def status_rows():
    rows = []
    pending = []
    for abbr in TARGET:
        p, d = find_metrics(abbr)
        if not d:
            pending.append(abbr)
            rows.append((abbr, None, None, None, "-"))
            continue
        m = d["test_metrics"]
        rows.append(
            (
                abbr,
                m.get("test_acc"),
                m.get("test_dice"),
                m.get("test_MIoU"),
                str(p.parent.parent),
            )
        )
    return rows, pending


def supervisor_alive() -> bool:
    pid_file = LOG_DIR / "pending_parallel.pid"
    if not pid_file.is_file():
        return False
    try:
        pid = int(pid_file.read_text().strip())
    except Exception:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def active_trains() -> list[str]:
    import subprocess

    try:
        out = subprocess.check_output(
            ["bash", "-lc", r"pgrep -af 'python -u train\.py --config' | grep -oP -- '--exp_name \K\S+' | sort -u"],
            text=True,
        )
        return [x for x in out.splitlines() if x.strip()]
    except Exception:
        return []


def format_body(rows, note: str) -> str:
    lines = [
        f"LG_Med pending experiments finished",
        f"host: {socket.gethostname()}",
        f"time: {datetime.now().isoformat(timespec='seconds')}",
        f"git: {os.popen('git -C %s rev-parse --short HEAD' % ROOT).read().strip()}",
        f"note: {note}",
        "",
        f"{'ID':16s} {'Acc':>8} {'Dice':>8} {'Jac':>8}  run",
    ]
    for abbr, acc, dice, jac, run in rows:
        if dice is None:
            lines.append(f"{abbr:16s} {'—':>8} {'—':>8} {'—':>8}  {run}")
        else:
            lines.append(f"{abbr:16s} {acc:8.4f} {dice:8.4f} {jac:8.4f}  {run}")
    lines.append("")
    lines.append(f"log: {LOG_DIR / 'pending_parallel_nohup.log'}")
    return "\n".join(lines)


def send_email(subject: str, body: str, secrets: dict) -> None:
    user = secrets.get("GMAIL_USER") or TO_ADDR
    password = secrets.get("GMAIL_APP_PASSWORD")
    to_addr = secrets.get("NOTIFY_EMAIL") or TO_ADDR
    host = secrets.get("SMTP_HOST", "smtp.gmail.com")
    port = int(secrets.get("SMTP_PORT", "465"))
    if not password:
        raise RuntimeError(
            f"Missing GMAIL_APP_PASSWORD. Write it to {SECRETS} as GMAIL_APP_PASSWORD=xxxx"
        )
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr
    import ssl
    ctx = ssl.create_default_context()
    # AutoDL often blocks 587; prefer SSL 465, fall back to STARTTLS 587.
    last_err = None
    for attempt_port, mode in ((port, "ssl"), (465, "ssl"), (587, "starttls")):
        try:
            if mode == "ssl":
                with smtplib.SMTP_SSL(host, attempt_port, timeout=60, context=ctx) as smtp:
                    smtp.login(user, password)
                    smtp.sendmail(user, [to_addr], msg.as_string())
            else:
                with smtplib.SMTP(host, attempt_port, timeout=60) as smtp:
                    smtp.ehlo()
                    smtp.starttls(context=ctx)
                    smtp.ehlo()
                    smtp.login(user, password)
                    smtp.sendmail(user, [to_addr], msg.as_string())
            return
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"SMTP send failed: {last_err}")


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    watch_log = LOG_DIR / "notify_watch.log"
    sent_marker = LOG_DIR / "notify_email_sent.txt"

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with watch_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"watching {TARGET}; email -> {TO_ADDR}; secrets={SECRETS}")

    while True:
        rows, pending = status_rows()
        trains = active_trains()
        alive = supervisor_alive()
        log(f"pending={pending or 'none'} trains={trains or 'none'} supervisor={'up' if alive else 'down'}")

        all_done = not pending
        # also finish if supervisor dead, no trains, and we have at least some results
        drained = (not alive) and (not trains) and not pending

        if all_done or drained:
            note = "all 6 metrics present" if all_done else "queue drained"
            body = format_body(rows, note)
            summary_path = LOG_DIR / "pending_summary.txt"
            summary_path.write_text(body + "\n", encoding="utf-8")
            log("wrote " + str(summary_path))

            if sent_marker.is_file():
                log("email already sent earlier; exiting")
                return 0

            secrets = load_secrets()
            # retry secrets for a while in case user drops password later
            for attempt in range(1, 61):
                secrets = load_secrets()
                try:
                    send_email(
                        subject=f"[LG_Med] pending experiments done ({socket.gethostname()})",
                        body=body,
                        secrets=secrets,
                    )
                    sent_marker.write_text(
                        datetime.now().isoformat(timespec="seconds") + "\n" + body + "\n",
                        encoding="utf-8",
                    )
                    log(f"email sent to {secrets.get('NOTIFY_EMAIL') or TO_ADDR}")
                    return 0
                except Exception as e:
                    log(f"send attempt {attempt} failed: {e}")
                    time.sleep(60)
            log("gave up sending email after retries; summary left on disk")
            return 1

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    sys.exit(main())
