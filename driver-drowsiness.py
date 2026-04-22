import cv2
import time
import os
import numpy as np

# ── Pi 5 compatible buzzer via gpiozero ──────────────────────────────────────
from gpiozero import PWMOutputDevice

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  – edit these values to tune behaviour
# ═══════════════════════════════════════════════════════════════════════════════
BUZZER_PIN        = 23      # GPIO BCM pin number for the buzzer
EYE_CLOSED_FRAMES = 20      # consecutive "no-eye" frames before alert fires
FRAME_WIDTH       = 320     # processing width  (lower = faster, less accurate)
FRAME_HEIGHT      = 240     # processing height
PROCESS_EVERY_N   = 2       # only run detection on every Nth frame (skip rest)
EYE_ROI_FRACTION  = 0.60    # fraction of face height to search for eyes (top %)
# ═══════════════════════════════════════════════════════════════════════════════

# ── Buzzer helpers ────────────────────────────────────────────────────────────
buzzer = PWMOutputDevice(BUZZER_PIN)

def buzzer_on():
    """Activate the buzzer at 1 kHz, 50 % duty cycle."""
    buzzer.frequency = 1000
    buzzer.value = 0.5

def buzzer_off():
    """Silence the buzzer."""
    buzzer.value = 0

# ── Haar cascade loader with path fallback (Pi OS Bookworm vs Bullseye) ───────
_CASCADE_SEARCH_DIRS = [
    "/usr/share/opencv4/haarcascades",   # Bullseye / older Pi OS
    "/usr/share/opencv/haarcascades",    # Bookworm / Pi 5 default
    "/usr/local/share/opencv4/haarcascades",
]

def _find_cascade(filename: str) -> str:
    """Return the first existing path for *filename*, or raise FileNotFoundError."""
    for directory in _CASCADE_SEARCH_DIRS:
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Cascade '{filename}' not found in any of: {_CASCADE_SEARCH_DIRS}\n"
        "Install with: sudo apt-get install libopencv-dev"
    )

face_cascade = cv2.CascadeClassifier(_find_cascade("haarcascade_frontalface_default.xml"))
eye_cascade  = cv2.CascadeClassifier(_find_cascade("haarcascade_eye.xml"))

if face_cascade.empty() or eye_cascade.empty():
    raise RuntimeError("One or both Haar cascades failed to load correctly.")

print("[INFO] Cascades loaded successfully.")

# ── Camera setup (V4L2 backend avoids slow auto-negotiation on Pi 5) ──────────
def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        # fallback: try default backend
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera – check connection and permissions.")
    return cap

# ── Main detection loop ───────────────────────────────────────────────────────
def main():
    cap     = open_camera(0)
    counter = 0          # consecutive frames with no eyes detected
    frame_n = 0          # frame counter for skipping
    eyes_detected = False

    print("[INFO] Drowsiness detection started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame grab failed – retrying…")
                time.sleep(0.05)
                continue

            frame_n += 1

            # ── Skip frames to reduce CPU load ────────────────────────────────
            if frame_n % PROCESS_EVERY_N != 0:
                # Still display the latest result but skip heavy detection
                _draw_status(frame, counter, eyes_detected)
                cv2.imshow("Drowsiness Detector", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ── Resize for fast processing (display still at full size) ────────
            small = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            # ── Preprocessing: grayscale + histogram equalisation ─────────────
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)   # improves detection in low / variable light

            # ── Face detection ────────────────────────────────────────────────
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),           # ignore tiny spurious detections
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            eyes_detected = False

            for (x, y, w, h) in faces:
                # Only scan the upper portion of the face (where eyes actually are)
                eye_h = int(h * EYE_ROI_FRACTION)
                roi_gray = gray[y : y + eye_h, x : x + w]

                eyes = eye_cascade.detectMultiScale(
                    roi_gray,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(20, 20)
                )

                if len(eyes) > 0:
                    eyes_detected = True
                    break   # no need to check remaining faces

            # ── Drowsiness counter logic ──────────────────────────────────────
            if eyes_detected:
                counter = 0
            else:
                counter += 1

            # ── Alert logic ───────────────────────────────────────────────────
            if counter >= EYE_CLOSED_FRAMES:
                print(f"[ALERT] DROWSINESS DETECTED! (closed {counter} frames)")
                buzzer_on()
            else:
                buzzer_off()

            # ── Overlay status text and display ───────────────────────────────
            _draw_status(frame, counter, eyes_detected)
            cv2.imshow("Drowsiness Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        buzzer_off()
        buzzer.close()
        print("[INFO] Resources released.")


def _draw_status(frame: np.ndarray, counter: int, eyes_detected: bool) -> None:
    """Overlay a coloured status banner on *frame* (in-place)."""
    alert = counter >= EYE_CLOSED_FRAMES
    color = (0, 0, 255) if alert else (0, 200, 0)
    label = "DROWSY! WAKE UP!" if alert else ("Eyes Open" if eyes_detected else f"Eyes Closed [{counter}]")
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), color, -1)
    cv2.putText(frame, label, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)


if __name__ == "__main__":
    main()
