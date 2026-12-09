"""Generate local credentials once, preserving an existing configuration."""

import os
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
text = (root / ".env.example").read_text(encoding="utf-8")
for key in ("SECRET_KEY", "ADMIN_INVITE", "VIEWER_INVITE"):
    text = text.replace(
        "\n" + key + "=\n", "\n" + key + "=" + secrets.token_urlsafe(32) + "\n"
    )
try:
    fd = os.open(root / ".env", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    raise SystemExit("Đã có .env, giữ cấu hình hiện tại.")
with os.fdopen(fd, "w", encoding="utf-8") as out:
    out.write(text)
print("Đã tạo .env. Dùng ADMIN_INVITE hoặc VIEWER_INVITE trong file để đăng ký.")
