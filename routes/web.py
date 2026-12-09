import hmac
import math
import re
import secrets
import sqlite3
import time
from functools import wraps
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from services.runtime import PanBusy

bp = Blueprint("web", __name__)
EMAIL = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def db():
    return current_app.extensions["store"]


def run():
    return current_app.extensions["vital"]


def admin(fn):
    @wraps(fn)
    @login_required
    def inner(*a, **kw):
        if current_user.role != "admin":
            abort(403, description="Chỉ quản trị viên được thực hiện thao tác này.")
        return fn(*a, **kw)

    return inner


def fields(form):
    name, email, phone, username = [
        form.get(k, "").strip() for k in ("name", "email", "phone", "username")
    ]
    if not 1 <= len(name) <= 100 or len(email) > 254 or not EMAIL.fullmatch(email):
        raise ValueError("Kiểm tra lại họ tên và địa chỉ email.")
    if not re.fullmatch(r"[+0-9 ()-]{7,22}", phone) or not re.fullmatch(
        r"[\w.-]{3,40}", username
    ):
        raise ValueError("Kiểm tra số điện thoại và tên đăng nhập (3–40 ký tự).")
    return name, email, phone, username


def hash_password(p):
    if not p:
        raise ValueError("Vui lòng nhập mật khẩu.")
    return generate_password_hash(p)


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        try:
            contact = fields(request.form)
            password = hash_password(request.form.get("password", ""))
            invite = request.form.get("invite", "").encode()
            c = run().cfg
            if not invite:
                role = "viewer"
            elif hmac.compare_digest(invite, c.admin_code.encode()):
                role = "admin"
            elif hmac.compare_digest(invite, c.viewer_code.encode()):
                role = "viewer"
            else:
                raise ValueError("Mã mời không hợp lệ.")
            with db().open() as conn:
                conn.execute(
                    "INSERT INTO users(name,email,phone,username,password,role) VALUES(?,?,?,?,?,?)",
                    (*contact, password, role),
                )
            flash("Đã tạo tài khoản. Bạn có thể đăng nhập.")
            return redirect(url_for("web.login"))
        except (ValueError, sqlite3.IntegrityError) as e:
            flash(
                str(e)
                if isinstance(e, ValueError)
                else "Tên đăng nhập hoặc email đã được sử dụng."
            )
    return render_template("account.html", page="register", profile=request.form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        with db().open() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username=?",
                (request.form.get("username", ""),),
            ).fetchone()
            if row and check_password_hash(
                row["password"], request.form.get("password", "")
            ):
                from app import User

                token = secrets.token_urlsafe(32)
                conn.execute(
                    "DELETE FROM sessions WHERE expires<=? OR token=?",
                    (time.time(), session.get("_user_id", "")),
                )
                conn.execute(
                    "INSERT INTO sessions VALUES(?,?,?)",
                    (token, row["id"], time.time() + 8 * 3600),
                )
                session.clear()
                login_user(User(row, token))
                session.permanent = True
                return redirect(url_for("web.dashboard"))
        flash("Tên đăng nhập hoặc mật khẩu chưa chính xác.")
    return render_template("account.html", page="login", profile={})


@bp.post("/logout")
@login_required
def logout():
    with db().open() as conn:
        conn.execute("DELETE FROM sessions WHERE token=?", (current_user.id,))
    logout_user()
    session.clear()
    return redirect(url_for("web.login"))


@bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    row = db().user(current_user.id)
    if request.method == "POST":
        try:
            contact = fields(request.form)
            if not check_password_hash(
                row["password"], request.form.get("current_password", "")
            ):
                raise ValueError("Mật khẩu hiện tại chưa đúng.")
            new = request.form.get("password", "")
            pw = hash_password(new) if new else row["password"]
            with db().open() as conn:
                conn.execute(
                    "UPDATE users SET name=?,email=?,phone=?,username=?,password=? WHERE id=?",
                    (*contact, pw, current_user.uid),
                )
                if new:
                    conn.execute(
                        "DELETE FROM sessions WHERE uid=? AND token<>?",
                        (current_user.uid, current_user.id),
                    )
            flash("Đã lưu thông tin cá nhân.")
            return redirect(url_for("web.profile"))
        except (ValueError, sqlite3.IntegrityError) as e:
            flash(
                str(e)
                if isinstance(e, ValueError)
                else "Tên đăng nhập hoặc email đã được sử dụng."
            )
    return render_template("account.html", page="profile", profile=row)


@bp.get("/")
@login_required
def dashboard():
    return render_template("dashboard.html", sim=run().cfg.sim, config=run().config())


@bp.get("/api/state")
@login_required
def state():
    return jsonify(run().snapshot())


@bp.get("/api/frame")
@login_required
def frame():
    r = run()
    with r.lock:
        img = r.image if time.monotonic() - r.image_time < 3.5 else None
    if img is None:
        return "", 503
    if request.args.get("after", type=int) == img["seq"]:
        return "", 204
    return jsonify(img)


@bp.get("/api/history")
@login_required
def history():
    before = request.args.get("before", default=2**63 - 1, type=int)
    return jsonify(db().events(before=max(1, min(before, 2**63 - 1))))


@bp.post("/api/settings")
@admin
def settings():
    data = request.get_json()
    ranges = dict(
        threshold=(0.01, 0.99),
        bpm_low=(30, 150),
        bpm_high=(40, 200),
        spo2_low=(50, 100),
        sustain=(1, 180),
        bpm_delta=(1, 120),
        spo2_drop=(1, 30),
    )
    if not isinstance(data, dict) or set(data) != set(ranges) | {"recipient"}:
        abort(400, description="Thiếu hoặc thừa trường cấu hình.")
    try:
        for k, (lo, hi) in ranges.items():
            val = float(data[k])
            if not math.isfinite(val) or not lo <= val <= hi:
                raise ValueError(k)
            data[k] = val
        if data["bpm_low"] >= data["bpm_high"]:
            raise ValueError("bpm_low / bpm_high")
        addr = data["recipient"].strip()
        if addr and (len(addr) > 254 or not EMAIL.fullmatch(addr)):
            raise ValueError("email")
        data["recipient"] = addr
    except (ValueError, TypeError, AttributeError) as exc:
        abort(400, description=f"Giá trị cấu hình không hợp lệ ({exc}).")
    run().save_config(data)
    return jsonify(ok=True)


@bp.post("/api/events/<int:eid>/ack")
@admin
def ack(eid):
    if eid >= 2**63 or not db().acknowledge(eid, current_user.uid):
        abort(404)
    return jsonify(ok=True)


@bp.post("/api/servo/pan")
@login_required
def pan():
    data = request.get_json(silent=True)
    if (not isinstance(data, dict) or set(data) != {"direction"}
            or data.get("direction") not in ("left", "right")):
        abort(400, description="Chỉ nhận hướng trái hoặc phải.")
    try:
        goal = run().pan(data["direction"])
    except PanBusy as exc:
        return jsonify(error=str(exc)), 409
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503
    return jsonify(goal=goal), 202


@bp.post("/api/test-alert/<kind>")
@admin
def test_alert(kind):
    if kind not in ("orange", "red"):
        abort(404)

    if run().cfg.sim:
        abort(400, description="Hãy đặt MODE=live và khởi động lại web để thử email.")

    try:
        event_id = db().queue_test_alert(kind, current_user.uid,
                                         snapshot=run().email_snapshot("test_" + kind))
    except ValueError as exc:
        abort(400, description=str(exc))

    return jsonify(ok=True, event_id=event_id), 202

@bp.post("/api/camera/source")
@admin
def camera_source():
    import uuid
    r = run()
    source = (request.get_json(silent=True) or {}).get("source")
    if source not in ("pi", "laptop") or r.cfg.sim:
        abort(400, description="Chọn nguồn camera trong chế độ live.")
    with r.lock:
        if source == "laptop":
            if r.publisher is not None:
                abort(409, description="Một tab đang phát camera. Chọn camera Pi trước khi đổi laptop.")
            token = uuid.uuid4().hex
            r.switch_camera((current_user.id, token))
            return jsonify(token=token)
        r.switch_camera(None)
    return jsonify(ok=True)


@bp.post("/api/camera/laptop-frame")
@admin
def laptop_frame():
    from io import BytesIO
    import numpy as np
    from PIL import Image
    r = run()
    owner = (current_user.id, request.headers.get("X-Camera-Token"))
    with r.lock:
        if r.publisher != owner or r.cfg.sim:
            abort(409)
    if request.mimetype != "image/jpeg":
        abort(415)
    try:
        with Image.open(BytesIO(request.get_data()), formats=["JPEG"]) as image:
            if image.width > 640 or image.height > 480:
                abort(400)
            frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    except (OSError, ValueError, Image.DecompressionBombError):
        abort(400, description="Khung JPEG không hợp lệ.")
    with r.lock:
        if r.publisher != owner:
            abort(409)
        r.seq += 1
        r.publisher_seen = time.monotonic()
        epoch = r.epoch
        r.raw = (r.seq, epoch, r.publisher_seen, frame)
        r.frames.append(r.publisher_seen, frame)
        r.devices["camera"] = "ok"
        preview = r.devices["ai"] != "ok"
    if preview:
        r.put_image(frame, [], epoch)
    return "", 204
