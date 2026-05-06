<div align="center">

# 🔥 Fire & Smoke Detection System

### Real-Time AI-Powered Surveillance with Instant Alerts

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=for-the-badge)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)](LICENSE)

> A production-ready fire and smoke detection system powered by YOLOv8 deep learning.  
> Detects threats in real time via live camera feed and instantly notifies via email with screenshots.

</div>

---

## 📸 System Preview

```
╔══════════════════════════════════════════════════════╗
║   FIRE & SMOKE DETECTION SYSTEM  —  v3.1 FIXED      ║
║   YOLOv8 · Real-Time · Email Alerts · Sound          ║
╚══════════════════════════════════════════════════════╝
```

The HUD displays live FPS, per-class detection status with progress bars, a blinking alert banner on detection, and a scrolling event log — all rendered directly on the camera feed.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎯 **Real-Time Detection** | YOLOv8 model (`optimized150.pt`) runs inference on every camera frame |
| 📧 **Instant Email Alerts** | Automated email with attached screenshot sent the moment a threat is confirmed |
| 🔊 **Sound Notifications** | Plays `alert_sound.mp3` simultaneously with the email alert |
| 🖥️ **Professional HUD** | Live overlay with FPS counter, detection cards, progress bars, and event log |
| ⏱️ **Duration Thresholds** | Requires sustained detection (2s fire / 3s smoke) to eliminate false positives |
| 🔁 **Alert Cooldown** | 30-second cooldown between repeat alerts to prevent spam |
| 📷 **Screenshot Logging** | Auto-saves timestamped screenshots to `/screenshots` on every alert |
| 🔌 **Startup Email Test** | Verifies Gmail SMTP credentials before detection starts |
| 🔄 **Retry Logic** | Email sending retries automatically on transient network failures |

---

## 🗂️ Project Structure

```
FIRE_SMOKE_YOLON11/
│
├── 📄 YOLOv8LiveCam.py        # Main detection script (run this)
├── 📄 YOLOv8.py               # Offline model testing on images/videos
├── 🤖 optimized150.pt         # Trained YOLOv8 model weights
├── 🔊 alert_sound.mp3         # Alert audio file
├── 📋 requirements.txt        # Python dependencies
│
├── 📁 screenshots/            # Auto-created — alert screenshots saved here
├── 📁 test_pics/              # Sample images for offline testing
├── 📁 test_videos/            # Sample videos for offline testing
└── 📁 venv/                   # Python virtual environment
```

---

## ⚙️ Requirements

- Python **3.10** or higher
- A connected webcam or IP camera
- Gmail account with **App Password** configured (see setup below)
- `alert_sound.mp3` placed in the project root

### Python Dependencies

```
ultralytics
opencv-python
pygame
numpy
```

> `smtplib` and `email` are part of Python's standard library — no install needed.

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/TalhaKarakoyunlu/Fire-and-Smoke-Detection.git
cd Fire-and-Smoke-Detection
```

### 2. Create & Activate Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gmail App Password

> ⚠️ Regular Gmail passwords will **not** work. You must generate an App Password.

1. Go to [myaccount.google.com](https://myaccount.google.com) → **Security**
2. Enable **2-Step Verification**
3. Go to [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords)
4. Generate a new App Password (select "Mail" → "Windows Computer")
5. Copy the 16-character password

Then open `YOLOv8LiveCam.py` and update the `CONFIG` block:

```python
CONFIG = {
    "sender_email"    : "your_email@gmail.com",
    "sender_password" : "xxxx xxxx xxxx xxxx",   # Your App Password
    "receiver_email"  : "recipient@gmail.com",
}
```

### 5. Place Model & Sound Files

Ensure these files are in the project root:
- `optimized150.pt` — trained model weights
- `alert_sound.mp3` — alert audio

---

## ▶️ Running the System

```bash
python YOLOv8LiveCam.py
```

On startup you will see:

```
✅  Email login successful — alerts will be sent.
    Detection running. Press Q to quit.
```

If email login fails, the error message will tell you exactly what to fix before detection begins.

### Offline Testing (Images / Videos)

```bash
python YOLOv8.py
```

Use this to test the model against files in `test_pics/` or `test_videos/` without a live camera.

---

## 🔍 How Detection Works

```
Camera Frame
     │
     ▼
YOLOv8 Inference  ──►  Raw Detections
     │
     ▼
Confidence Filter
  FIRE  > 0.55
  SMOKE > 0.75
     │
     ▼
Duration Accumulator
  FIRE  ≥ 2.0 seconds
  SMOKE ≥ 3.0 seconds
     │
     ▼
Alert Cooldown Check  (30 seconds since last alert?)
     │
     ▼
  🚨 ALERT TRIGGERED
  ├── 📷 Screenshot saved
  ├── 📧 Email sent (with attachment)
  └── 🔊 Sound played
```

The duration threshold ensures a brief flash or reflection does **not** trigger a false alarm. Detection must be **sustained** to fire an alert.

---

## ⚙️ Configuration Reference

All settings are in the `CONFIG` dictionary at the top of `YOLOv8LiveCam.py`:

| Parameter | Default | Description |
|---|---|---|
| `camera_index` | `0` | Camera device index (`0` = built-in, `1` = external) |
| `model_path` | `optimized150.pt` | Path to YOLO model weights |
| `inference_size` | `640` | Input image size for YOLO inference |
| `base_conf` | `0.3` | Minimum confidence for any detection to appear |
| `fire_confidence` | `0.55` | Minimum confidence to count as a fire detection |
| `smoke_confidence` | `0.75` | Minimum confidence to count as a smoke detection |
| `fire_duration_threshold` | `2.0` | Seconds of continuous fire detection before alert |
| `smoke_duration_threshold` | `3.0` | Seconds of continuous smoke detection before alert |
| `alert_cooldown` | `30` | Seconds to wait before sending a repeat alert |

---

## 🛠️ Troubleshooting

### ❌ "Could not open video source"
```python
# Try a different camera index in CONFIG
"camera_index": 1   # or 2, 3 ...
```

### ❌ "Email AUTH FAILED"
- Make sure **2-Step Verification** is ON in your Google Account
- Use an **App Password**, not your regular Gmail password
- Spaces in the App Password are fine — paste it exactly as given

### ❌ "Email sent but never received"
- Check your **Spam / Junk** folder
- Confirm `receiver_email` is correct in `CONFIG`
- On exit, wait for the console to show `✅ All emails processed` before closing

### ❌ Alert sound not playing
- Confirm `alert_sound.mp3` exists in the project root
- Ensure `pygame` is installed: `pip install pygame`

### ❌ Low FPS / slow detection
- Reduce `inference_size` from `640` to `416` or `320`
- Close other GPU-heavy applications
- Use a dedicated GPU if available

---

## 📊 Detection Classes

| Class ID | Label | Confidence Threshold | Duration Threshold |
|---|---|---|---|
| `0` | 🔥 FIRE | 55% | 2.0 seconds |
| `1` | 💨 SMOKE | 75% | 3.0 seconds |

Smoke requires higher confidence because it visually resembles fog, clouds, and steam, making it inherently harder to classify.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ using [Ultralytics YOLOv8](https://ultralytics.com) · [OpenCV](https://opencv.org) · [Pygame](https://pygame.org)

</div>