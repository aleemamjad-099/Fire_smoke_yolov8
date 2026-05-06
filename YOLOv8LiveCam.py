"""
╔══════════════════════════════════════════════════════╗
║   FIRE & SMOKE DETECTION SYSTEM  —  v3.1 FIXED      ║
║   YOLOv8 · Real-Time · Email Alerts · Sound          ║
║   FIX: Immediate email on detection                  ║
╚══════════════════════════════════════════════════════╝
"""

import os
import time
import smtplib
import threading
import logging
from email.message import EmailMessage
from collections import deque

import cv2
import numpy as np
import pygame
from ultralytics import YOLO

# ╔══════════════════════════════════════════════════════╗
# ║                    CONFIGURATION                     ║
# ╚══════════════════════════════════════════════════════╝
CONFIG = {
    # ── Camera ──────────────────────────────────────────
    "camera_index"            : 0,

    # ── Model ───────────────────────────────────────────
    "model_path"              : "optimized150.pt",
    "inference_size"          : 640,
    "base_conf"               : 0.3,

    # ── Detection thresholds ─────────────────────────────
    "fire_confidence"         : 0.55,
    "smoke_confidence"        : 0.75,
    "fire_duration_threshold" : 2.0,   # seconds — jitna kam utna jaldi alert
    "smoke_duration_threshold": 3.0,   # seconds

    # ── Alert cooldown (seconds between repeat alerts) ───
    "alert_cooldown"          : 30,

    # ── Email ────────────────────────────────────────────
    # IMPORTANT: Gmail mein 2-Step Verification ON karo
    # phir App Password banao: myaccount.google.com/apppasswords
    "sender_email"            : "aleemamjad099@gmail.com",
    "sender_password"         : "fldd rvev rwfl ayzy",   # App Password (spaces OK)
    "receiver_email"          : "aleemamjad25@gmail.com",

    # ── Sound ────────────────────────────────────────────
    "alert_sound_path"        : "alert_sound.mp3",

    # ── Paths ────────────────────────────────────────────
    "screenshot_dir"          : "screenshots",
}

CLASS_MAP = {0: "FIRE", 1: "SMOKE"}

# ╔══════════════════════════════════════════════════════╗
# ║                  HUD DESIGN TOKENS                   ║
# ╚══════════════════════════════════════════════════════╝
C = {
    "bg_dark"    : (10,  12,  18),
    "panel"      : (18,  22,  32),
    "border"     : (40,  48,  65),
    "accent"     : (0,   200, 255),
    "green"      : (0,   220, 120),
    "fire_color" : (0,   80,  255),
    "smoke_color": (160, 140, 100),
    "warn_yellow": (0,   220, 255),
    "white"      : (245, 245, 245),
    "grey"       : (120, 125, 135),
    "black"      : (0,   0,   0),
}

FONT      = cv2.FONT_HERSHEY_DUPLEX
FONT_MONO = cv2.FONT_HERSHEY_PLAIN

# ╔══════════════════════════════════════════════════════╗
# ║                      LOGGING                         ║
# ╚══════════════════════════════════════════════════════╝
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

os.makedirs(CONFIG["screenshot_dir"], exist_ok=True)

# Pygame safe init
try:
    pygame.mixer.init()
    SOUND_OK = True
except Exception as e:
    log.warning(f"Pygame init failed (sound disabled): {e}")
    SOUND_OK = False


# ╔══════════════════════════════════════════════════════╗
# ║           ACTIVE EMAIL THREADS TRACKER               ║
# ╚══════════════════════════════════════════════════════╝
_email_threads: list = []   # sab email threads yahan store honge


# ╔══════════════════════════════════════════════════════╗
# ║              EMAIL TEST ON STARTUP                   ║
# ╚══════════════════════════════════════════════════════╝
def test_email_connection() -> bool:
    """
    Startup par email connection check karta hai.
    Agar fail ho to reason bata deta hai.
    """
    log.info("Testing email connection ...")
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
            smtp.login(CONFIG["sender_email"], CONFIG["sender_password"])
        log.info("✅  Email login successful — alerts will be sent.")
        return True
    except smtplib.SMTPAuthenticationError:
        log.error("❌  Email AUTH FAILED — check App Password!")
        log.error("    Steps: Google Account → Security → 2-Step Verification ON")
        log.error("    Then: myaccount.google.com/apppasswords → generate password")
        return False
    except smtplib.SMTPConnectError:
        log.error("❌  Cannot reach smtp.gmail.com — check internet connection.")
        return False
    except Exception as e:
        log.error(f"❌  Email test failed: {e}")
        return False


# ╔══════════════════════════════════════════════════════╗
# ║                    ALERT SYSTEM                      ║
# ╚══════════════════════════════════════════════════════╝
def play_alert_sound():
    if not SOUND_OK:
        return
    def _play():
        try:
            pygame.mixer.music.load(CONFIG["alert_sound_path"])
            pygame.mixer.music.play()
        except Exception as e:
            log.warning(f"Sound error: {e}")
    threading.Thread(target=_play, daemon=True).start()


def send_email(subject: str, body: str, screenshot_path: str):
    """
    FIX 1: Blocking send WITH proper error logging.
    FIX 2: Retry logic — 2 attempts.
    Thread mein run hota hai taake UI freeze na ho.
    """
    def _send():
        for attempt in range(1, 3):   # 2 attempts
            try:
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"]    = CONFIG["sender_email"]
                msg["To"]      = CONFIG["receiver_email"]
                msg.set_content(body)

                # Screenshot attach karo
                if os.path.exists(screenshot_path):
                    with open(screenshot_path, "rb") as f:
                        msg.add_attachment(
                            f.read(),
                            maintype="image",
                            subtype="jpeg",
                            filename=os.path.basename(screenshot_path)
                        )
                else:
                    log.warning(f"Screenshot not found: {screenshot_path}")

                with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as smtp:
                    smtp.login(CONFIG["sender_email"], CONFIG["sender_password"])
                    smtp.send_message(msg)

                log.info(f"✅  Email sent to {CONFIG['receiver_email']}  (attempt {attempt})")
                return   # success — bahar nikal jao

            except smtplib.SMTPAuthenticationError:
                log.error("❌  SMTP Auth Error — App Password galat hai!")
                return   # retry se fayda nahi auth error mein

            except smtplib.SMTPException as e:
                log.error(f"❌  SMTP error (attempt {attempt}): {e}")

            except OSError as e:
                log.error(f"❌  Network error (attempt {attempt}): {e}")

            except Exception as e:
                log.error(f"❌  Unexpected email error (attempt {attempt}): {e}")

            if attempt < 2:
                log.info("    Retrying in 3 seconds ...")
                time.sleep(3)

        log.error("❌  Email failed after 2 attempts.")

    # daemon=False — program exit par ye thread pura hoga, kill nahi hoga
    t = threading.Thread(target=_send, daemon=False)
    _email_threads.append(t)
    t.start()


def save_screenshot(label: str, frame) -> str:
    ts   = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(CONFIG["screenshot_dir"], f"{label.lower()}_{ts}.jpg")
    cv2.imwrite(path, frame)
    log.info(f"📸  Screenshot saved: {path}")
    return path


def trigger_alert(label: str, frame):
    """
    FIX 3: Screenshot pehle save karo, phir email bhejo.
    Ye ensure karta hai attachment available ho.
    """
    log.warning(f"🚨  TRIGGERING ALERT for {label}")

    # 1. Screenshot save karo (blocking — taake path ready ho)
    path = save_screenshot(label, frame)

    # 2. Sound bajao (non-blocking)
    play_alert_sound()

    # 3. Email bhejo (non-blocking thread)
    subject = f"🔥 ALERT: {label.capitalize()} Detected — Fire & Smoke System"
    body    = (
        f"⚠️  ALERT: {label.upper()} has been detected by the surveillance system.\n\n"
        f"Time     : {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"System   : Fire & Smoke Detection v3.1\n"
        f"Screenshot: {os.path.basename(path)}\n\n"
        f"Foran attention required! Screenshot attached."
    )
    send_email(subject, body, path)


# ╔══════════════════════════════════════════════════════╗
# ║                    FPS TRACKER                       ║
# ╚══════════════════════════════════════════════════════╝
class FPSTracker:
    def __init__(self, window: int = 20):
        self._q = deque(maxlen=window)

    def tick(self) -> float:
        self._q.append(time.perf_counter())
        if len(self._q) < 2:
            return 0.0
        return (len(self._q) - 1) / (self._q[-1] - self._q[0])


# ╔══════════════════════════════════════════════════════╗
# ║                   HUD RENDERER                       ║
# ╚══════════════════════════════════════════════════════╝
class HUD:
    _blink         = True
    _blink_counter = 0

    @staticmethod
    def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.55):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi   = frame[y1:y2, x1:x2]
        solid = np.full_like(roi, color, dtype=np.uint8)
        frame[y1:y2, x1:x2] = cv2.addWeighted(solid, alpha, roi, 1 - alpha, 0)

    @staticmethod
    def _progress_bar(frame, x, y, w, h, value, max_val, fg_color):
        pct    = min(value / max(max_val, 0.001), 1.0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["border"], -1)
        fill_w = int(w * pct)
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + h), fg_color, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["border"], 1)

    @classmethod
    def draw(cls, frame, fps, detections, state, thresholds, event_log, total_alerts):
        h, w = frame.shape[:2]

        cls._blink_counter += 1
        if cls._blink_counter % 18 == 0:
            cls._blink = not cls._blink

        # TOP BAR
        cls._alpha_rect(frame, 0, 0, w, 48, C["bg_dark"], alpha=0.82)
        cv2.putText(frame, "FIRE & SMOKE DETECTION SYSTEM",
                    (12, 32), FONT, 0.65, C["accent"], 1, cv2.LINE_AA)
        ts = time.strftime("%Y-%m-%d   %H:%M:%S")
        ts_w = cv2.getTextSize(ts, FONT_MONO, 1.1, 1)[0][0]
        cv2.putText(frame, ts, ((w - ts_w) // 2, 30),
                    FONT_MONO, 1.1, C["white"], 1, cv2.LINE_AA)
        fps_col = C["green"] if fps >= 15 else C["warn_yellow"] if fps >= 8 else C["fire_color"]
        cv2.putText(frame, f"FPS {fps:05.1f}",
                    (w - 130, 32), FONT, 0.60, fps_col, 1, cv2.LINE_AA)
        cv2.line(frame, (0, 48), (w, 48), C["accent"], 1)

        # LEFT STATUS CARDS
        panel_w = 220
        px, py  = 8, 58
        labels_cfg = {
            "FIRE" : (C["fire_color"],  thresholds["FIRE"][1]),
            "SMOKE": (C["smoke_color"], thresholds["SMOKE"][1]),
        }
        any_alert = any(detections.values())

        for i, (label, (col, max_dur)) in enumerate(labels_cfg.items()):
            is_det = detections.get(label, False)
            dur    = state[label]["duration"]
            yc     = py + i * 92

            bg_col = col if is_det else C["panel"]
            cls._alpha_rect(frame, px, yc, px + panel_w, yc + 84, bg_col,
                            alpha=0.20 if is_det else 0.72)
            cv2.rectangle(frame, (px, yc), (px + panel_w, yc + 84),
                          col if is_det else C["border"], 1)

            dot_col = col if (is_det and cls._blink) else C["grey"]
            cv2.circle(frame, (px + 16, yc + 20), 7, dot_col, -1)

            cv2.putText(frame, label,
                        (px + 30, yc + 26), FONT, 0.70, C["white"], 1, cv2.LINE_AA)
            status = "DETECTED" if is_det else "CLEAR"
            cv2.putText(frame, status,
                        (px + 30, yc + 46), FONT, 0.45,
                        col if is_det else C["grey"], 1, cv2.LINE_AA)

            bx = px + 10
            by = yc + 58
            bw = panel_w - 20
            cls._progress_bar(frame, bx, by, bw, 10, dur, max_dur, col)
            cv2.putText(frame, f"{dur:.1f}s / {max_dur:.0f}s",
                        (bx, yc + 80), FONT_MONO, 0.85, C["grey"], 1, cv2.LINE_AA)

        # CENTRE ALERT BANNER
        if any_alert and cls._blink:
            active = " & ".join(l for l, d in detections.items() if d)
            btxt   = f"  WARNING  {active} DETECTED  "
            bw_txt = cv2.getTextSize(btxt, FONT, 0.85, 2)[0][0]
            bx1 = (w - bw_txt - 20) // 2
            bx2 = bx1 + bw_txt + 20
            by1 = h // 2 - 30
            by2 = h // 2 + 20
            cls._alpha_rect(frame, bx1, by1, bx2, by2, C["fire_color"], alpha=0.80)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), C["white"], 2)
            cv2.putText(frame, btxt, (bx1 + 10, h // 2 + 8),
                        FONT, 0.85, C["white"], 2, cv2.LINE_AA)

        # SYSTEM ACTIVE badge
        if not any_alert:
            badge = "  SYSTEM ACTIVE  |  MONITORING  "
            bw_b  = cv2.getTextSize(badge, FONT, 0.50, 1)[0][0]
            cv2.putText(frame, badge, ((w - bw_b) // 2, h - 36),
                        FONT, 0.50, C["green"], 1, cv2.LINE_AA)

        # RIGHT EVENT LOG
        log_w = 265
        lx    = w - log_w - 8
        ly    = 58
        rows  = min(len(event_log), 7)
        lh    = rows * 22 + 38
        cls._alpha_rect(frame, lx, ly, lx + log_w, ly + lh, C["panel"], alpha=0.78)
        cv2.rectangle(frame, (lx, ly), (lx + log_w, ly + lh), C["border"], 1)
        cv2.putText(frame, f"EVENT LOG  [{total_alerts} alerts]",
                    (lx + 8, ly + 18), FONT, 0.38, C["accent"], 1, cv2.LINE_AA)
        cv2.line(frame, (lx, ly + 22), (lx + log_w, ly + 22), C["border"], 1)
        for j, entry in enumerate(event_log[-7:]):
            ec = C["fire_color"] if "FIRE" in entry else \
                 C["smoke_color"] if "SMOKE" in entry else C["grey"]
            cv2.putText(frame, entry, (lx + 6, ly + 36 + j * 22),
                        FONT_MONO, 0.82, ec, 1, cv2.LINE_AA)

        # CORNER BRACKETS
        bl = 22
        for (cx, cy) in [(0, 48), (w, 48), (0, h), (w, h)]:
            dx = bl if cx == 0 else -bl
            dy = bl if cy == 48 else -bl
            cv2.line(frame, (cx, cy), (cx + dx, cy), C["accent"], 2)
            cv2.line(frame, (cx, cy), (cx, cy + dy), C["accent"], 2)

        # BOTTOM BAR
        cls._alpha_rect(frame, 0, h - 26, w, h, C["bg_dark"], alpha=0.82)
        cv2.line(frame, (0, h - 26), (w, h - 26), C["accent"], 1)
        cv2.putText(frame,
                    "MODEL: optimized150.pt  |  YOLOv8  |  Press Q to quit",
                    (12, h - 7), FONT_MONO, 0.82, C["grey"], 1, cv2.LINE_AA)

        return frame


# ╔══════════════════════════════════════════════════════╗
# ║                    MAIN LOOP                         ║
# ╚══════════════════════════════════════════════════════╝
def main():
    log.info("=" * 55)
    log.info("  FIRE & SMOKE DETECTION SYSTEM  —  v3.1 FIXED")
    log.info("=" * 55)

    # ── FIX 4: Startup par email test karo ──────────────
    email_ok = test_email_connection()
    if not email_ok:
        log.warning("⚠️  Email disabled — detection will still run but no alerts sent.")

    log.info("Loading model ...")
    model = YOLO(CONFIG["model_path"])

    log.info(f"Opening camera (index {CONFIG['camera_index']}) ...")
    cap = cv2.VideoCapture(CONFIG["camera_index"])
    if not cap.isOpened():
        log.error("Could not open camera. Change 'camera_index' in CONFIG.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps_tracker  = FPSTracker()
    event_log    = []
    total_alerts = 0

    thresholds = {
        "FIRE" : (CONFIG["fire_confidence"],  CONFIG["fire_duration_threshold"]),
        "SMOKE": (CONFIG["smoke_confidence"], CONFIG["smoke_duration_threshold"]),
    }

    # ── FIX 5: last_alert alag track karo per-label ─────
    state = {
        label: {
            "duration"  : 0.0,
            "last_alert": 0.0,   # 0 matlab kabhi alert nahi hua
        }
        for label in CLASS_MAP.values()
    }

    WIN = "Fire & Smoke Detection  |  Press Q to quit"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 960, 600)

    log.info("Detection running. Press Q to quit.\n")

    prev_time = time.perf_counter()   # accurate delta ke liye

    while True:
        ok, frame = cap.read()
        if not ok:
            log.warning("Empty frame received.")
            break

        # ── Accurate delta time ──────────────────────────
        now_perf = time.perf_counter()
        delta    = now_perf - prev_time
        delta    = min(delta, 0.5)   # max 0.5s clamp (pause ke baad)
        prev_time = now_perf

        fps = fps_tracker.tick()

        # ── Inference ────────────────────────────────────
        results   = model.predict(
            source=frame,
            imgsz=CONFIG["inference_size"],
            conf=CONFIG["base_conf"],
            show=False, verbose=False
        )
        raw_boxes = results[0].boxes

        # ── Filter boxes ─────────────────────────────────
        detected = {label: False for label in CLASS_MAP.values()}
        kept_idx = []

        for i, box in enumerate(raw_boxes):
            cls_idx    = int(box.cls[0])
            confidence = float(box.conf[0])
            label      = CLASS_MAP.get(cls_idx)
            if label is None:
                continue
            conf_thresh, _ = thresholds[label]
            if confidence >= conf_thresh:
                detected[label] = True
                kept_idx.append(i)

        # ── Annotate frame ───────────────────────────────
        annotated = frame.copy()

        for i in kept_idx:
            box           = raw_boxes[i]
            x1,y1,x2,y2  = map(int, box.xyxy[0])
            cls_idx       = int(box.cls[0])
            confidence    = float(box.conf[0])
            label         = CLASS_MAP.get(cls_idx, "?")
            color         = C["fire_color"] if label == "FIRE" else C["smoke_color"]

            blen = 20
            for (cx, cy) in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
                dx = blen  if cx == x1 else -blen
                dy = blen  if cy == y1 else -blen
                cv2.line(annotated, (cx, cy), (cx+dx, cy), color, 2)
                cv2.line(annotated, (cx, cy), (cx, cy+dy), color, 2)

            badge = f"{label}  {confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(badge, FONT, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw+10, y1), color, -1)
            cv2.putText(annotated, badge,
                        (x1+5, y1-5), FONT, 0.55, C["white"], 1, cv2.LINE_AA)

        # ── Duration tracking & IMMEDIATE alerts ─────────
        now = time.time()

        for label, is_detected in detected.items():
            s             = state[label]
            _, dur_thresh = thresholds[label]

            if is_detected:
                s["duration"] += delta
            else:
                # FIX 6: Sirf reset karo agar clear ho jaye
                s["duration"] = max(0.0, s["duration"] - delta * 0.5)

            # ── ALERT CONDITION ──────────────────────────
            # Duration threshold pura hua
            # AND cooldown period guzar chuki hai
            time_since_last = now - s["last_alert"]
            cooldown_ok     = time_since_last >= CONFIG["alert_cooldown"]

            if s["duration"] >= dur_thresh and cooldown_ok and email_ok:
                log.warning(f"🚨  ALERT: {label} for {s['duration']:.1f}s → sending email!")
                trigger_alert(label, annotated)
                event_log.append(f"{time.strftime('%H:%M:%S')}  {label} ALERT")
                total_alerts   += 1
                s["last_alert"] = now
                s["duration"]   = 0.0   # reset after alert

        # ── Draw HUD ─────────────────────────────────────
        final = HUD.draw(annotated, fps, detected, state,
                         thresholds, event_log, total_alerts)

        cv2.imshow(WIN, final)

        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), ord("d")):
            log.info("User requested exit.")
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── Pending emails ka wait karo ───────────────────────
    pending = [t for t in _email_threads if t.is_alive()]
    if pending:
        log.info(f"⏳  {len(pending)} email(s) send ho rahi hain — please wait ...")
        for t in pending:
            t.join(timeout=30)   # max 30 sec wait per thread
        log.info("✅  All emails processed.")

    log.info("System shut down cleanly.")


if __name__ == "__main__":
    main()