import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager

DEFAULTS = dict(
    threshold=0.85,
    fall_model="fsacnn_t64",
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
            """)
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("PRAGMA table_info(mail)").fetchall()
            migrate = bool(old) and not any(r["name"]=="recipient" and r["pk"] for r in old)
            if migrate:
                db.execute("ALTER TABLE mail RENAME TO mail_legacy")
            db.execute("""CREATE TABLE IF NOT EXISTS mail(
                event_id INTEGER NOT NULL REFERENCES events, recipient TEXT NOT NULL COLLATE NOCASE,
                msg_id TEXT UNIQUE NOT NULL, attempts INTEGER DEFAULT 0, due REAL NOT NULL,
                sent REAL, error TEXT, PRIMARY KEY(event_id, recipient))""")
            db.execute("""CREATE TABLE IF NOT EXISTS event_email_images(
                event_id INTEGER PRIMARY KEY REFERENCES events(id),
                recipient TEXT NOT NULL COLLATE NOCASE,
                jpeg BLOB NOT NULL, captured REAL NOT NULL)""")
            # Separate opt-in marker preserves the original schema and rollback compatibility.
            db.execute("""CREATE TABLE IF NOT EXISTS event_email_all_users(
                event_id INTEGER PRIMARY KEY REFERENCES event_email_images(event_id) ON DELETE CASCADE)""")
            if migrate:
                columns = "event_id,recipient,msg_id,attempts,due,sent,error"
                db.execute(f"INSERT INTO mail({columns}) SELECT {columns} FROM mail_legacy")
                db.execute("DROP TABLE mail_legacy")
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES(1,?)", (json.dumps(DEFAULTS),)
            )

            settings = json.loads(db.execute("SELECT body FROM settings WHERE id=1").fetchone()[0])
            if settings.get("fall_model") != DEFAULTS["fall_model"]:
                settings["threshold"] = DEFAULTS["threshold"]
                settings["fall_model"] = DEFAULTS["fall_model"]
                db.execute("UPDATE settings SET body=? WHERE id=1", (json.dumps(settings),))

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
            values = json.loads(db.execute("SELECT body FROM settings").fetchone()[0])
            values.pop("fall_model", None)
            return {k: values.get(k, DEFAULTS[k]) for k in ("threshold", "recipient")}

    def user(self, token):
        with self.open() as db:
            row = db.execute(
                "SELECT u.* FROM sessions s JOIN users u ON u.id=s.uid WHERE s.token=? AND s.expires>?",
                (token, time.time()),
            ).fetchone()
            return dict(row) if row else None

    def start_event(self, kind, detail, sim=False, *, snapshot=None):
        if kind not in ("red", "test_red") and not kind.startswith("red:"):
            raise ValueError("Chỉ hỗ trợ cảnh báo đỏ")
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
            if not sim:
                relative = json.loads(db.execute("SELECT body FROM settings").fetchone()[0]).get("recipient", "")
                relative = relative.strip()
                addresses = db.execute("""
                    SELECT trim(email) COLLATE NOCASE FROM users WHERE trim(email) <> ''
                    UNION SELECT trim(?) COLLATE NOCASE WHERE trim(?) <> ''
                """, (relative, relative)).fetchall()
                # Opt-in applies only to this event and its frozen mail queue.
                all_users = os.getenv("VH_EMAIL_IMAGE_ALL_USERS", "0").strip() == "1"
                if addresses and (relative or all_users) and snapshot is not None:
                    jpeg, captured = snapshot
                    if (isinstance(jpeg, bytes) and 0 < len(jpeg) <= 256 * 1024
                            and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
                            and math.isfinite(captured)):
                        db.execute("INSERT INTO event_email_images VALUES(?,?,?,?)",
                                   (eid, relative, jpeg, captured))
                        if all_users:
                            db.execute("INSERT INTO event_email_all_users VALUES(?)", (eid,))
                db.executemany("INSERT INTO mail(event_id,recipient,msg_id,due) VALUES(?,?,?,?)",
                               [(eid, row[0], f"<{uuid.uuid4().hex}@vital-horizon.local>", now)
                                for row in addresses])
            return eid

    def queue_test_alert(self, kind, uid, *, snapshot=None):
        labels = {"red":"nghi ngờ té ngã"}
        return self.start_event("test_" + kind, "[TEST] Thử cảnh báo " + labels[kind], snapshot=snapshot)

    def end_event(self, kind):
        with self.open() as db:
            db.execute(
                "UPDATE events SET ended=? WHERE kind=? AND ended IS NULL",
                (time.time(), kind),
            )

    def events(self, before=None, limit=30, active=False):
        query = """SELECT e.*, u.name AS actor_name, CASE
                    WHEN EXISTS(SELECT 1 FROM mail WHERE event_id=e.id AND sent IS NULL AND error IS NOT NULL) THEN 'retry'
                    WHEN EXISTS(SELECT 1 FROM mail WHERE event_id=e.id AND sent IS NULL) THEN 'queued'
                    WHEN EXISTS(SELECT 1 FROM mail WHERE event_id=e.id) THEN 'sent'
                    ELSE 'off' END AS mail_state FROM events e LEFT JOIN users u ON u.id=e.actor
                    WHERE (e.kind IN ('red','test_red') OR e.kind LIKE 'red:%') AND e.id < ?"""
        if active:
            query += " AND e.ended IS NULL"
        with self.open() as db:
            return [
                dict(dict(row), kind=row["kind"].removeprefix("test_").split(":")[0], event_key=row["kind"], is_test=row["kind"].startswith("test_"))
                for row in db.execute(
                    query + " ORDER BY e.id DESC LIMIT ?", (before or 2**63 - 1, limit)
                )
            ]

    def acknowledge(self, event, uid):
        with self.open() as db:
            if not db.execute("SELECT 1 FROM events WHERE id=?", (event,)).fetchone():
                return False
            db.execute(
                "UPDATE events SET ack=?,actor=?,ended=CASE WHEN kind IN ('test_red','test_orange') THEN coalesce(ended,?) ELSE ended END WHERE id=? AND ack IS NULL",
                (time.time(), uid, time.time(), event),
            )
            return True
