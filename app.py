import atexit
import os
from datetime import timedelta
from flask import Flask, request, render_template, jsonify
from flask_login import LoginManager, UserMixin, current_user
from flask_socketio import SocketIO
from flask_wtf.csrf import CSRFProtect, validate_csrf
from wtforms.validators import ValidationError
from config import Settings
from database.store import Store
from services.runtime import Runtime


class User(UserMixin):
    def __init__(self, row, token):
        self.id = token
        self.uid = row["id"]
        self.name = row["name"]
        self.role = row["role"]


def create_app(cfg=None, run_workers=False):
    cfg = cfg or Settings()
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=cfg.key,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "0") == "1",
        MAX_CONTENT_LENGTH=32 * 1024,
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
        WTF_CSRF_TIME_LIMIT=8 * 3600,
    )
    store = Store(cfg.data / "vital.sqlite3")
    runtime = Runtime(cfg, store)
    app.extensions.update(vital=runtime, store=store)
    login = LoginManager(app)
    login.login_view = "web.login"
    @app.before_request
    def camera_upload_limit():
        if request.endpoint == "web.laptop_frame":
            request.max_content_length = 256 * 1024

    CSRFProtect(app)
    io = SocketIO(app, async_mode="threading", max_http_buffer_size=16384)

    @login.user_loader
    def load(token):
        row = store.user(token)
        return User(row, token) if row else None

    @io.on("connect")
    def connect(auth):
        if not current_user.is_authenticated or not isinstance(auth, dict):
            return False
        try:
            validate_csrf(auth.get("csrf"))
        except ValidationError:
            return False
        return True

    @app.after_request
    def protect(resp):
        resp.headers.update(
            {
                "Cache-Control": "private, no-store",
                "Referrer-Policy": "same-origin",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob: mediastream:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return resp

    @app.errorhandler(400)
    @app.errorhandler(403)
    def rejected(err):
        if request.path.startswith("/api/"):
            return jsonify(error=str(err.description)), err.code
        return render_template("error.html", error=str(err.description)), err.code

    from routes.web import bp

    app.register_blueprint(bp)
    if run_workers:
        # Socket packets carry only an invalidation signal. Protected HTTP serves all health data.
        runtime.start(lambda: io.emit("refresh"))
        atexit.register(runtime.close)
    return app


if __name__ == "__main__":
    app = create_app(run_workers=True)
    app.extensions["socketio"].run(
        app,
        # host="127.0.0.1",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        allow_unsafe_werkzeug=True,
        use_reloader=False,
    )
