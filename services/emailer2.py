import os
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formatdate
from datetime import datetime


def smtp_send(job):
    msg = EmailMessage()
    sender = os.environ["SMTP_FROM"]
    msg["From"], msg["To"], msg["Message-ID"] = sender, job["recipient"], job["msg_id"]
    msg["Date"] = formatdate(job["started"], localtime=True)
    # label = (
    #     "ĐỎ · Nghi ngờ té ngã" if job["kind"] == "red" else "CAM · Chỉ số bất thường"
    # )
    # # msg["Subject"] = "VITAL HORIZON | " + label
    # is_test = job["detail"].startswith("[TEST]")
    # prefix = "[TEST] " if is_test else ""
    # msg["Subject"] = f"{prefix}SMTP | {label}"
    kind = job["kind"].removeprefix("test_")
    is_test = job["kind"].startswith("test_")
    label = "ĐỎ · Nghi ngờ té ngã" if kind == "red" else "CAM · Chỉ số bất thường"
    prefix = "[TEST] " if is_test else ""
    msg["Subject"] = f"{prefix}SMTP | {label}"
    when = (
        datetime.fromtimestamp(job["started"])
        .astimezone()
        .isoformat(timespec="seconds")
    )
    # msg.set_content(
    #     f"{label}\nSự kiện #{job['event_id']} · {when}\n{job['detail']}\nVui lòng liên hệ kiểm tra và xác nhận trên dashboard."
    # )
    instruction = (
        "Đây là email kiểm tra hệ thống. Người nhận không cần xử lý."
        if is_test
        else "Vui lòng liên hệ kiểm tra và xác nhận trên dashboard."
    )
    msg.set_content(
        f"{prefix}{label}\n"
        f"Sự kiện #{job['event_id']} · {when}\n"
        f"{job['detail']}\n\n"
        f"{instruction}"
    )
    host = os.environ["SMTP_HOST"]
    ctx = ssl.create_default_context()
    implicit = os.getenv("SMTP_TLS", "starttls") == "implicit"
    port = int(os.getenv("SMTP_PORT", "465" if implicit else "587"))
    client = (
        smtplib.SMTP_SSL(host, port, timeout=10, context=ctx)
        if implicit
        else smtplib.SMTP(host, port, timeout=10)
    )
    with client:
        if not implicit:
            client.starttls(context=ctx)
        if os.getenv("SMTP_USER"):
            client.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        client.send_message(msg)


def deliver_one(store, send=smtp_send):
    # One mail consumer per appliance. Persist before retrying; no SQLite lock during I/O.
    with store.open() as db:
        # job = db.execute(
        #     """SELECT m.*, e.kind,e.detail,e.started FROM mail m JOIN events e ON e.id=m.event_id
        #         WHERE m.sent IS NULL AND m.due<=? ORDER BY (e.kind='red') DESC,m.due LIMIT 1""",
        #     (time.time(),),
        # ).fetchone()
        job = db.execute(
            """SELECT m.*, e.kind,e.detail,e.started FROM mail m JOIN events e ON e.id=m.event_id
                WHERE m.sent IS NULL AND m.due<=? ORDER BY (e.kind IN ('red', 'test_red')) DESC, m.due LIMIT 1""",
            (time.time(),),
        ).fetchone()
    if job is None:
        return False
    try:
        send(dict(job))
    except Exception as exc:
        delay = min(3600, 5 * 2 ** min(job["attempts"], 10))
        with store.open() as db:
            db.execute(
                "UPDATE mail SET attempts=attempts+1,due=?,error=? WHERE event_id=?",
                (time.time() + delay, type(exc).__name__, job["event_id"]),
            )
    else:
        with store.open() as db:
            db.execute(
                "UPDATE mail SET attempts=attempts+1,sent=?,error=NULL WHERE event_id=?",
                (time.time(), job["event_id"]),
            )
    return True
