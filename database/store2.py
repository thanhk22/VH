import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

DEFAULTS = dict(
    threshold=0.35,
    bpm_low=50,
    bpm_high=110,
    spo2_low=92,
    sustain=10,
    bpm_delta=25,
    spo2_drop=4,
    recipient="",
)


class Store:
    def __init__(self, path):
        self.path = path
        with self.open() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                phone TEXT NOT NULL, username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password TEXT NOT NULL, role TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, uid INTEGER NOT NULL REFERENCES users, expires REAL NOT NULL);
              CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, kind TEXT NOT NULL,
                detail TEXT NOT NULL, started REAL NOT NULL, ended REAL, ack REAL, actor INTEGER REFERENCES users);
              CREATE UNIQUE INDEX IF NOT EXISTS one_episode ON events(kind) WHERE ended IS NULL;
              CREATE TABLE IF NOT EXISTS mail(event_id INTEGER PRIMARY KEY REFERENCES events, recipient TEXT NOT NULL,
                msg_id TEXT UNIQUE NOT NULL, attempts INTEGER DEFAULT 0, due REAL NOT NULL, sent REAL, error TEXT);
            """)
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES(1,?)", (json.dumps(DEFAULTS),)
            )

    @contextmanager
    def open(self, immediate=False):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if immediate:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def settings(self):
        with self.open() as db:
            return json.loads(db.execute("SELECT body FROM settings").fetchone()[0])

    def user(self, token):
        with self.open() as db:
            row = db.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id=s.uid WHERE s.token=? AND s.expires>?",
                (token, time.time()),
            ).fetchone()
            return dict(row) if row else None

    def start_event(self, kind, detail, sim=False):
        with self.open(True) as db:
            active = db.execute(
                "SELECT id FROM events WHERE kind=? AND ended IS NULL", (kind,)
            ).fetchone()
            if active:
                return active[0]
            now = time.time()
            eid = db.execute(
                "INSERT INTO events(kind,detail,started) VALUES(?,?,?)",
                (kind, detail, now),
            ).lastrowid
            recipient = json.loads(
                db.execute("SELECT body FROM settings").fetchone()[0]
            )["recipient"]
            if recipient and not sim:
                db.execute(
                    "INSERT INTO mail(event_id,recipient,msg_id,due) VALUES(?,?,?,?)",
                    (eid, recipient, f"<{uuid.uuid4().hex}@vital-horizon.local>", now),
                )
            return eid

    # def queue_test_alert(self, kind, uid):
    #     details = {
    #         "orange": "[TEST] Thử email cảnh báo SpO₂ bất thường.",
    #         "red": "[TEST] Thử email cảnh báo nghi ngờ té ngã.",
    #     }
    #     detail = details[kind]
    #     now = time.time()

    #     with self.open(True) as conn:
    #         row = conn.execute("SELECT body FROM settings WHERE id=1").fetchone()
    #         recipient = json.loads(row["body"]).get("recipient", "").strip()
    #         if not recipient:
    #             raise ValueError("Hãy lưu Email người thân trong Cấu hình cảnh báo.")

    #         # Đóng và xác nhận ngay sự kiện thử để không kích hoạt còi/servo.
    #         event_id = conn.execute(
    #             """INSERT INTO events(kind, detail, started, ended, ack, actor)
    #                VALUES (?, ?, ?, ?, ?, ?)""",
    #             (kind, detail, now, now, now, uid),
    #         ).lastrowid

    #         conn.execute(
    #             """INSERT INTO mail(event_id, recipient, msg_id, due)
    #                VALUES (?, ?, ?, ?)""",
    #             (event_id, recipient, f"<{uuid.uuid4().hex}@vital-horizon.local>", now),
    #         )
    #         return event_id
    def queue_test_alert(self, kind, uid):
        details = {
            "orange": "[TEST] Thử cảnh báo SpO₂: còi ngắt quãng và gửi email.",
            "red": "[TEST] Thử cảnh báo té ngã: còi liên tục và gửi email.",
        }
        if kind not in details:
            raise ValueError("Loại cảnh báo thử không hợp lệ.")

        test_kind = f"test_{kind}"

        with self.open(True) as conn:
            # Bấm nhiều lần khi đang thử cùng màu chỉ tạo một sự kiện và một thư.
            existing = conn.execute(
                "SELECT id FROM events WHERE kind=? AND ended IS NULL",
                (test_kind,),
            ).fetchone()
            if existing:
                return existing["id"]

            row = conn.execute("SELECT body FROM settings WHERE id=1").fetchone()
            recipient = json.loads(row["body"]).get("recipient", "").strip()
            if not recipient:
                raise ValueError("Hãy lưu Email người thân trước khi thử.")

            now = time.time()
            event_id = conn.execute(
                "INSERT INTO events(kind, detail, started) VALUES (?, ?, ?)",
                (test_kind, details[kind], now),
            ).lastrowid

            conn.execute(
                """INSERT INTO mail(event_id, recipient, msg_id, due)
                   VALUES (?, ?, ?, ?)""",
                (event_id, recipient, f"<{uuid.uuid4().hex}@vital-horizon.local>", now),
            )
            return event_id

    def end_event(self, kind):
        with self.open() as db:
            db.execute(
                "UPDATE events SET ended=? WHERE kind=? AND ended IS NULL",
                (time.time(), kind),
            )

    def events(self, before=None, limit=30, active=False):
        query = """SELECT e.*, u.name AS actor_name, CASE WHEN m.sent IS NOT NULL THEN 'sent'
                    WHEN m.error IS NOT NULL THEN 'retry' WHEN m.event_id IS NOT NULL THEN 'queued'
                    ELSE 'off' END AS mail_state FROM events e LEFT JOIN users u ON u.id=e.actor
                    LEFT JOIN mail m ON m.event_id=e.id WHERE e.id < ?"""
        if active:
            query += " AND e.ended IS NULL"
        # with self.open() as db:
        #     return [
        #         dict(row)
        #         for row in db.execute(
        #             query + " ORDER BY e.id DESC LIMIT ?", (before or 2**63 - 1, limit)
        #         )
        #     ]
        with self.open() as db:
            rows = db.execute(
                query + " ORDER BY e.id DESC LIMIT ?",
                (before or 2**63 - 1, limit),
            )
            events = []
            for row in rows:
                event = dict(row)
                event["is_test"] = event["kind"] in ("test_red", "test_orange")
                event["kind"] = event["kind"].removeprefix("test_")
                events.append(event)
            return events

    # def acknowledge(self, event, uid):
    #     with self.open() as db:
    #         if not db.execute("SELECT 1 FROM events WHERE id=?", (event,)).fetchone():
    #             return False
    #         db.execute(
    #             "UPDATE events SET ack=?,actor=? WHERE id=? AND ack IS NULL",
    #             (time.time(), uid, event),
    #         )
    #         return True
    def acknowledge(self, event, uid):
        now = time.time()
        with self.open(True) as db:
            row = db.execute(
                "SELECT kind FROM events WHERE id=?", (event,)
            ).fetchone()
            if row is None:
                return False

            if row["kind"] in ("test_red", "test_orange"):
                # Dừng bài test và cho phép thử lại ngay.
                db.execute(
                    """UPDATE events SET ack=?, actor=?, ended=?
                       WHERE id=? AND ack IS NULL""",
                    (now, uid, now, event),
                )
            else:
                # Cảnh báo thật: người dùng xác nhận; AI/cảm biến quyết định
                # khi nào tình trạng đã trở về bình thường.
                db.execute(
                    """UPDATE events SET ack=?, actor=?
                       WHERE id=? AND ack IS NULL""",
                    (now, uid, event),
                )
            return True
