import os
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formatdate, formataddr, parseaddr, make_msgid
from datetime import datetime, timedelta, timezone
from html import escape

IMAGE_TTL = 24 * 3600
VN = timezone(timedelta(hours=7))


def local_time(value):
    return datetime.fromtimestamp(value, VN).strftime('%H:%M:%S · %d/%m/%Y (UTC+7)')


def build_message(job):
    """HTML + plain text + optional inline JPEG. No network operations."""
    msg = EmailMessage()
    sender = os.environ['SMTP_FROM']
    display, address = parseaddr(sender)
    msg['From'] = formataddr((display or 'Vital Horizon', address))
    msg['To'], msg['Message-ID'] = job['recipient'], job['msg_id']
    msg['Date'] = formatdate(job['started'], usegmt=True)
    kind = job['kind']
    test = kind.startswith('test_')
    red = kind.removeprefix('test_').split(':')[0] == 'red'
    level = 'Cảnh báo đỏ' if red else 'Cảnh báo cam'
    title = 'Phát hiện dấu hiệu té ngã' if red else 'Chỉ số sức khỏe bất thường'
    color, tint = ('#991b1b', '#fef2f2') if red else ('#9a3412', '#fff7ed')
    msg['Subject'] = ('[Kiểm thử] ' if test else '') + f'Vital Horizon – {title} (#{job["event_id"]})'
    when = local_time(job['started'])
    detail = str(job['detail'])
    if test:
        instruction = 'Đây là email kiểm thử hệ thống. Không phải sự kiện sức khỏe thật; không cần xử lý.'
    elif red:
        instruction = ('Hãy liên hệ hoặc đến kiểm tra người được giám sát sớm nhất có thể. '
                       'Nếu có dấu hiệu nguy hiểm hoặc không phản hồi, gọi cấp cứu 115. '
                       'Sau khi kiểm tra, xác nhận sự kiện trên trang giám sát.')
    else:
        instruction = ('Hãy kiểm tra người được giám sát và đo lại chỉ số bằng thiết bị đáng tin cậy. '
                       'Nếu có triệu chứng nghiêm trọng, gọi cấp cứu 115. '
                       'Xác nhận sự kiện trên trang giám sát sau khi kiểm tra.')
    jpeg = job.get('jpeg')
    has_image = isinstance(jpeg, bytes) and 0 < len(jpeg) <= 256 * 1024 and job.get('image_captured') is not None
    caption = ('Ảnh camera khi gửi yêu cầu kiểm thử' if test else
               'Khung hình tại lượt AI xác nhận ngã' if red else
               'Ảnh camera gần thời điểm cảnh báo (không xác nhận nguyên nhân chỉ số)')
    image_note = (f'{caption} · {local_time(job["image_captured"])}' if has_image else
                  'Không có ảnh camera trong email này.')
    disclaimer = 'Cảnh báo tự động hỗ trợ theo dõi, không phải chẩn đoán y khoa.'
    msg.set_content(f'Vital Horizon\n{level} – {title}\nSự kiện #{job["event_id"]}\n'
                    f'Thời gian: {when}\n{detail}\n\n{instruction}\n\n{image_note}\n{disclaimer}')
    img = ''
    if has_image:
        cid = make_msgid(domain='vital-horizon.local')
        img = (f'<img src="cid:{cid[1:-1]}" width="560" alt="Ảnh camera sự kiện" '
               'style="display:block;width:100%;max-width:560px;height:auto;border:0;border-radius:8px;">')
    # Inline CSS and layout tables are intentional for email-client compatibility.
    html = f'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;padding:0;background:#eef2f6;font-family:Arial,Helvetica,sans-serif;color:#172033;">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#eef2f6;"><tr><td align="center" style="padding:24px 12px;">
<table role="presentation" width="600" cellspacing="0" cellpadding="0" style="width:100%;max-width:600px;background:#fff;border:1px solid #dce3eb;border-radius:12px;overflow:hidden;">
<tr><td style="padding:24px;background:#132d3b;color:#fff;"><div style="font-size:22px;font-weight:bold;letter-spacing:1px;">VITAL HORIZON</div><div style="font-size:13px;color:#c5e1e4;margin-top:6px;">Hệ thống giám sát sức khỏe và an toàn</div></td></tr>
<tr><td style="padding:24px 20px 8px;"><span style="display:inline-block;background:{tint};color:{color};font-size:13px;font-weight:bold;padding:8px 12px;border-radius:6px;">{escape(('KIỂM THỬ · ' if test else '') + level.upper())}</span>
<h1 style="font-size:24px;line-height:1.3;margin:16px 0 8px;color:{color};">{escape(title)}</h1><p style="font-size:14px;line-height:1.6;margin:0;color:#526174;">Thông báo tự động từ hệ thống Vital Horizon.</p></td></tr>
<tr><td style="padding:12px 20px;"><table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f7f9fb;border:1px solid #e1e7ef;border-radius:8px;"><tr><td style="padding:16px;font-size:14px;line-height:1.7;"><strong>Mã sự kiện:</strong> #{escape(str(job['event_id']))}<br><strong>Thời gian:</strong> {escape(when)}<br><strong>Kết quả ghi nhận:</strong><br>{escape(detail).replace(chr(10), '<br>')}</td></tr></table></td></tr>
<tr><td style="padding:12px 20px;"><h2 style="font-size:16px;margin:0 0 10px;">Ảnh camera</h2>{img}<p style="font-size:12px;line-height:1.5;color:#526174;margin:8px 0 0;">{escape(image_note)}</p></td></tr>
<tr><td style="padding:12px 20px 24px;"><table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:{tint};border-left:4px solid {color};"><tr><td style="padding:16px;font-size:14px;line-height:1.7;"><strong style="color:{color};">{'Thông tin kiểm thử' if test else 'Việc cần thực hiện'}</strong><br>{escape(instruction)}</td></tr></table></td></tr>
<tr><td style="padding:18px 20px;background:#f1f5f9;font-size:12px;line-height:1.6;color:#526174;">{escape(disclaimer)}<br>Thông tin riêng tư dành cho người nhận được phép. Vui lòng không chuyển tiếp ảnh tùy tiện.<br>Vital Horizon · Thông báo hệ thống</td></tr>
</table></td></tr></table></body></html>'''
    msg.add_alternative(html, subtype='html')
    if has_image:
        msg.get_payload()[-1].add_related(jpeg, maintype='image', subtype='jpeg',
                                         cid=cid, filename=f'vital-horizon-{job["event_id"]}.jpg',
                                         disposition='inline')
    return msg


def smtp_send(job):
    msg = build_message(job)
    host = os.environ['SMTP_HOST']
    ctx = ssl.create_default_context()
    implicit = os.getenv('SMTP_TLS', 'starttls') == 'implicit'
    port = int(os.getenv('SMTP_PORT', '465' if implicit else '587'))
    client = (smtplib.SMTP_SSL(host, port, timeout=10, context=ctx) if implicit
              else smtplib.SMTP(host, port, timeout=10))
    with client:
        if not implicit:
            client.starttls(context=ctx)
        if os.getenv('SMTP_USER'):
            client.login(os.environ['SMTP_USER'], os.environ['SMTP_PASSWORD'])
        client.send_message(msg)


def deliver_one(store, send=smtp_send):
    now = time.time()
    # Never join image BLOBs into web event APIs. Only the authorized mail job
    # sees its image. Expired images are removed even when the queue is empty.
    with store.open() as db:
        if db.execute('SELECT 1 FROM event_email_images WHERE captured < ? LIMIT 1',
                      (now - IMAGE_TTL,)).fetchone():
            db.execute('DELETE FROM event_email_images WHERE captured < ?', (now - IMAGE_TTL,))
        job = db.execute(
            """SELECT m.*,e.kind,e.detail,e.started,i.jpeg,i.captured AS image_captured
               FROM mail m JOIN events e ON e.id=m.event_id
               LEFT JOIN event_email_images i ON i.event_id=e.id AND (EXISTS(SELECT 1 FROM event_email_all_users a WHERE a.event_id=i.event_id) OR i.recipient=m.recipient COLLATE NOCASE)
                   AND i.captured>=?
               WHERE m.sent IS NULL AND m.due<=?
               ORDER BY (e.kind IN ('red','test_red') OR e.kind LIKE 'red:%') DESC,m.due LIMIT 1""",
            (now - IMAGE_TTL, now),
        ).fetchone()
    if job is None:
        return False
    try:
        send(dict(job))
    except Exception as exc:
        delay = min(3600, 5 * 2 ** min(job['attempts'], 10))
        with store.open() as db:
            db.execute('UPDATE mail SET attempts=attempts+1,due=?,error=? WHERE msg_id=?',
                       (time.time() + delay, type(exc).__name__, job['msg_id']))
    else:
        with store.open() as db:
            db.execute('UPDATE mail SET attempts=attempts+1,sent=?,error=NULL WHERE msg_id=?',
                       (time.time(), job['msg_id']))
            db.execute("""DELETE FROM event_email_images WHERE event_id=? AND (
                (NOT EXISTS (SELECT 1 FROM event_email_all_users a WHERE a.event_id=event_email_images.event_id) AND recipient=? COLLATE NOCASE) OR
                (EXISTS (SELECT 1 FROM event_email_all_users a WHERE a.event_id=event_email_images.event_id) AND NOT EXISTS (
                    SELECT 1 FROM mail WHERE mail.event_id=event_email_images.event_id AND sent IS NULL
                )))""", (job['event_id'], job['recipient']))
    return True
