"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="csrf-token"]').content;
const admin = $("monitor").dataset.admin === "1";
const time = (n) => new Date(n * 1000).toLocaleTimeString("vi-VN");
const date = (n) => new Date(n * 1000).toLocaleString("vi-VN");
const vi = {
  stale: "Dữ liệu đã cũ",
  ok: "Hoạt động",
  starting: "Đang khởi động",
  waiting: "Chờ người",
  lost: "Mất dấu",
  paused: "Tạm dừng",
  tracking: "Theo dõi",
  no_contact: "Mất tiếp xúc",
  warmup: "Đang lấy mẫu",
  poor_signal: "Tín hiệu yếu",
  error: "Lỗi",
  idle: "Sẵn sàng",
  red: "Còi liên tục",
  orange: "Còi ngắt quãng",
  sent: "Đã gửi",
  queued: "Chờ gửi",
  retry: "Chờ gửi lại",
  off: "Tắt / chưa cấu hình",
};
const kinds = { red: "Nghi ngờ té ngã", orange: "Chỉ số bất thường" };
function el(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
let toastTimer;
function message(text) {
  $("feedback").textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("feedback").textContent = ""), 4500);
}
async function api(url, options = {}) {
  const r = await fetch(url, { signal: AbortSignal.timeout(7000), ...options });
  if (r.redirected && new URL(r.url).pathname === "/login") {
    location.replace("/login");
    throw Error("Phiên đã hết hạn");
  }
  if (!r.ok) {
    let detail;
    try {
      detail = (await r.json()).error;
    } catch {}
    throw Error(detail || "Yêu cầu thất bại (" + r.status + ")");
  }
  return r;
}
async function post(url, data = {}) {
  await api(url, {
    method: "POST",
    headers: { "X-CSRFToken": token, "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}
let oldPage = false,
  rows = [],
  updating = false,
  lastState = 0,
  lastFrame = 0;
function table(events) {
  rows = events;
  const box = $("historyrows");
  box.replaceChildren();
  if (!events.length) {
    const cell = el("td", "Chưa có cảnh báo");
    cell.colSpan = 5;
    const row = el("tr", "");
    row.append(cell);
    box.append(row);
  }
  for (const e of events) {
    const row = el("tr", "");
    for (const v of [
      date(e.started),
      kinds[e.kind],
      e.detail,
      vi[e.mail_state],
    ])
      row.append(el("td", v));
    const cell = el("td", "");
    if (e.ack)
      cell.textContent = (e.actor_name || "Đã xác nhận") + " · " + time(e.ack);
    else if (admin) {
      const b = el("button", "Xác nhận");
      b.className = "secondary";
      b.onclick = async () => {
        try {
          await post("/api/events/" + e.id + "/ack");
          oldPage = false;
          await refresh();
          message("Đã xác nhận sự kiện #" + e.id);
        } catch (err) {
          message(err.message);
        }
      };
      cell.append(b);
    } else cell.textContent = "Chờ xác nhận";
    row.append(cell);
    box.append(row);
  }
  $("history").disabled = events.length < 30;
  $("recent").hidden = !oldPage;
}
$("history").onclick = async () => {
  try {
    const next = await (
      await api("/api/history?before=" + rows.at(-1).id)
    ).json();
    oldPage = true;
    table(next);
  } catch (e) {
    message(e.message);
  }
};
$("recent").onclick = () => {
  oldPage = false;
  refresh();
};
if (admin) {
    document.querySelectorAll("[data-test-alert]").forEach((button) => {
      button.addEventListener("click", async () => {
        const kind = button.dataset.testAlert;
        const color = kind === "red" ? "đỏ" : "cam";

        button.disabled = true;
        try {
          await post("/api/test-alert/" + kind);
          // message("Đã xếp hàng email thử cảnh báo " + color + ". Xem cột Email trong lịch sử.");
          message("Cảnh báo thử " + color + " đang hoạt động. Bấm Dừng cảnh báo để tắt còi.");
          oldPage = false;
          await refresh();
        } catch (err) {
          message(err.message);
        } finally {
          button.disabled = false;
        }
      });
    });
  $("settings").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await post("/api/settings", Object.fromEntries(new FormData(e.target)));
      message("Đã áp dụng cấu hình.");
    } catch (err) {
      message(err.message);
    }
  };
  $("unlock").onclick = async () => {
    try {
      await post("/api/servo/unlock");
      message("Servo sẽ khóa người đầu tiên trong khung hình kế tiếp.");
    } catch (err) {
      message(err.message);
    }
  };
}
const chart = new Chart($("chart"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      { label: "BPM", borderColor: "#177353", data: [], yAxisID: "bpm" },
      {
        label: "SpO₂ (%)",
        borderColor: "#336a96",
        data: [],
        yAxisID: "oxygen",
      },
    ],
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    elements: {
      point: { radius: 0 },
      line: { borderWidth: 2, spanGaps: false },
    },
    scales: {
      x: { ticks: { maxTicksLimit: 5 } },
      bpm: { position: "left", title: { display: true, text: "BPM" } },
      oxygen: {
        position: "right",
        suggestedMin: 85,
        suggestedMax: 100,
        title: { display: true, text: "SpO₂ (%)" },
        grid: { drawOnChartArea: false },
      },
    },
  },
});
let socket;
let pendingAlarmIds = [];
let stoppingAlarm = false;

if (admin) {
  $("stopAlarm").onclick = async () => {
    if (stoppingAlarm || pendingAlarmIds.length === 0) return;

    // Chỉ xác nhận các sự kiện đã hiển thị lúc người dùng bấm.
    const ids = [...pendingAlarmIds];
    stoppingAlarm = true;
    $("stopAlarm").disabled = true;
    $("stopAlarmStatus").textContent = "Đang dừng cảnh báo…";

    try {
      for (const id of ids) {
        await post(`/api/events/${id}/ack`);
      }
      $("stopAlarmStatus").textContent = "Đã xác nhận cảnh báo.";
    } catch (err) {
      $("stopAlarmStatus").textContent = "Chưa dừng hết cảnh báo: " + err.message;
    } finally {
      stoppingAlarm = false;
      $("stopAlarm").disabled = false;
      await refresh();
    }
  };
}
async function refresh() {
  if (updating) return;
  updating = true;
  try {
    const s = await (await api("/api/state")).json();
    if (admin) {
      pendingAlarmIds = s.active
        .filter(event => event.ack == null)
        .map(event => event.id);

      $("stopAlarm").hidden = pendingAlarmIds.length === 0;

      if (pendingAlarmIds.length > 0 && !stoppingAlarm) {
        $("stopAlarmStatus").textContent = "";
      }
    }
    lastState = Date.now();
    $("connection").textContent = socket?.connected
      ? "Trực tuyến"
      : "Kết nối HTTP";
    $("bpm").textContent = s.bpm ?? "—";
    $("spo2").textContent = s.spo2 ?? "—";
    $("quality").textContent = vi[s.quality] || s.quality;
    $("fps").textContent = s.fps + " FPS";
    $("track").textContent = s.tracks.length
      ? s.tracks
          .map(
            (p) =>
              "#" +
              p.id +
              " " +
              p.label +
              (p.confidence == null
                ? ""
                : " " + Math.round(100 * p.confidence) + "%"),
          )
          .join(" · ")
      : "Chưa có Track ID";
    $("devices").replaceChildren();
    const names = {
      camera: "Webcam USB",
      ai: "AI",
      sensor: "MAX30100",
      servo: "Servo",
      buzzer: "Buzzer",
    };
    for (const [key, v] of Object.entries(s.devices)) {
      const row = el("div", "");
      row.append(el("dt", names[key] || key), el("dd", vi[v] || v));
      $("devices").append(row);
    }
    $("servo").textContent =
      "Target ID " +
      (s.target ?? "—") +
      " · Góc lệnh " +
      (s.angle ?? "—") +
      "°";
    const alerts = $("alarms");
    alerts.replaceChildren();
    for (const e of s.active.sort(
      (a, b) => Number(b.kind === "red") - Number(a.kind === "red"),
    )) {
      const box = el("div", "");
      box.className = "alarm " + e.kind;
      box.append(
        el("strong", (e.kind === "red" ? "ĐỎ" : "CAM") + " · " + kinds[e.kind]),
        el(
          "span",
          e.detail +
            " · " +
            time(e.started) +
            (e.ack ? " · Đã xác nhận" : " · Chờ xác nhận"),
        ),
      );
      alerts.append(box);
    }
    if (!oldPage) table(s.events);
    chart.data.labels = s.readings.map((r) => time(r[0]));
    chart.data.datasets.forEach(
      (set, i) => (set.data = s.readings.map((r) => r[i + 1])),
    );
    chart.update("none");
  } catch (e) {
    $("connection").textContent = "Mất kết nối";
    $("bpm").textContent = $("spo2").textContent = "—";
    $("quality").textContent = "Chưa có dữ liệu mới";
  } finally {
    updating = false;
  }
}
const edges = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
const canvas = $("video"),
  ctx = canvas.getContext("2d");
let image = null,
  meta = null,
  seq = -1;
function draw() {
  if (!image || !meta) return;
  canvas.width = meta.width;
  canvas.height = meta.height;
  ctx.drawImage(image, 0, 0);
  for (const person of meta.tracks) {
    const [x, y, x2, y2] = person.box;
    ctx.strokeStyle = person.label === "Abnormal" ? "#ff674c" : "#77e9b3";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    ctx.font = "bold 14px sans-serif";
    const text =
      "#" +
      person.id +
      " " +
      person.label +
      (person.confidence == null
        ? ""
        : " " + Math.round(person.confidence * 100) + "%");
    const baseline = Math.max(18, y - 3);
    ctx.fillStyle = "#102b29";
    ctx.fillRect(x, baseline - 15, ctx.measureText(text).width + 10, 19);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 4, baseline);
    if (!$("bones").checked) continue;
    const p = person.points;
    for (const [a, b] of edges) {
      if (p[a][2] < 0.3 || p[b][2] < 0.3) continue;
      ctx.beginPath();
      ctx.moveTo(p[a][0], p[a][1]);
      ctx.lineTo(p[b][0], p[b][1]);
      ctx.stroke();
    }
    for (const [px, py, score] of p) {
      if (score >= 0.3) {
        ctx.beginPath();
        ctx.arc(px, py, 2.7, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
}
$("bones").onchange = draw;
async function video() {
  try {
    if (!document.hidden) {
      const r = await api("/api/frame?after=" + seq);
      if (r.status !== 204) {
        const packet = await r.json();
        const im = new Image();
        im.src = "data:image/jpeg;base64," + packet.jpeg;
        await im.decode();
        seq = packet.seq;
        meta = packet;
        image = im;
        lastFrame = Date.now();
        $("empty").hidden = true;
        draw();
      }
    }
  } catch {}
  if (Date.now() - lastFrame > 3500) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    image = meta = null;
    seq = -1;
    $("empty").hidden = false;
    $("empty").textContent = "Chờ khung hình mới";
  }
  setTimeout(video, document.hidden ? 1000 : 120);
}
socket = io({ auth: { csrf: token } });
socket.on("refresh", refresh);
socket.on("disconnect", () => {
  $("connection").textContent = "Đang kết nối lại";
});
setInterval(() => {
  if (Date.now() - lastState > 1800) refresh();
}, 1500);
refresh();
video();
