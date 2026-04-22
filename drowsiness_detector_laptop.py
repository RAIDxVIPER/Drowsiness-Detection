"""

Controls:
    q - Quit
    r - Reset counters
    + - Increase EAR threshold (more sensitive)
    - - Decrease EAR threshold (less sensitive)

"""

import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance as dist
import time
import threading
import os
import sys
from collections import deque
from datetime import datetime

# ============================================================
# Try to import platform-specific audio alert
# ============================================================
ALERT_METHOD = None
try:
    import winsound
    ALERT_METHOD = "winsound"
except ImportError:
    ALERT_METHOD = "beep"  # Fallback — print beep character


# ============================================================
# CONFIGURATION — Tune these for your environment
# ============================================================
class Config:
    """All configurable parameters in one place."""
    
    # --- Eye Aspect Ratio (EAR) ---
    EAR_THRESHOLD = 0.22          # Below this = eye is closed (0.20-0.27 typical)
    EAR_CONSEC_FRAMES = 20        # Consecutive frames below threshold to trigger alert
    
    # --- Mouth Aspect Ratio (MAR) for yawn detection ---
    MAR_THRESHOLD = 0.75          # Above this = mouth wide open (yawning)
    MAR_CONSEC_FRAMES = 15        # Consecutive yawn frames to trigger alert
    
    # --- Drowsiness Scoring ---
    MICROSLEEP_FRAMES = 10        # Frames for microsleep detection (shorter than full drowsiness)
    
    # --- Camera ---
    CAMERA_INDEX = 0              # 0 = default webcam
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    
    # --- Alert ---
    ALERT_FREQUENCY = 2500        # Buzzer frequency in Hz (Windows only)
    ALERT_DURATION_MS = 500       # Buzzer duration in ms
    
    # --- Eyes Covered / Sunglasses Detection ---
    EYES_COVERED_EAR_THRESHOLD = 0.15   # EAR below this when face detected = eyes likely covered
    EYES_COVERED_FRAMES = 60            # Consecutive frames (~2 sec) to confirm eyes are covered
    EYES_COVERED_VARIANCE_MAX = 0.005   # Max EAR variance — covered eyes have near-zero variance
    EYES_COVERED_COOLDOWN = 10.0        # Seconds before re-alerting about goggles
    EYES_COVERED_BEEP_FREQ = 3000       # Beep frequency for goggles alert (higher pitch)
    EYES_COVERED_BEEP_MS = 300          # Duration of each beep
    EYES_COVERED_BEEP_PAUSE = 200       # Pause between beeps (ms)
    
    # --- Night Mode / Low-Light Enhancement ---
    NIGHT_MODE_AUTO = True              # Auto-detect low light and enable night mode
    NIGHT_MODE_BRIGHTNESS_THRESHOLD = 60  # Avg brightness below this = low light (0-255)
    NIGHT_MODE_GAMMA = 1.8              # Gamma correction value (>1 = brighten darks)
    NIGHT_MODE_CLAHE_CLIP = 3.0         # CLAHE clip limit (higher = more contrast boost)
    NIGHT_MODE_CLAHE_GRID = (8, 8)      # CLAHE tile grid size
    NIGHT_MODE_DETECTION_CONF = 0.3     # Lower MediaPipe confidence for night (default 0.5)
    NIGHT_MODE_TRACKING_CONF = 0.3      # Lower MediaPipe tracking confidence for night
    DAY_MODE_DETECTION_CONF = 0.5       # Normal MediaPipe detection confidence
    DAY_MODE_TRACKING_CONF = 0.5        # Normal MediaPipe tracking confidence
    
    # --- Display ---
    SHOW_LANDMARKS = True         # Draw eye landmarks on frame
    SHOW_METRICS = True           # Show EAR/MAR values on screen
    HUD_COLOR_NORMAL = (0, 255, 0)      # Green
    HUD_COLOR_WARNING = (0, 165, 255)   # Orange
    HUD_COLOR_ALERT = (0, 0, 255)       # Red
    HUD_COLOR_GOGGLES = (255, 0, 255)   # Magenta — for goggles warning
    HUD_COLOR_NIGHT = (255, 200, 0)     # Cyan-ish — for night mode indicator




# Right eye landmarks (6 points forming the eye shape)
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# Left eye landmarks (6 points forming the eye shape)
LEFT_EYE = [33, 160, 158, 133, 153, 144]

# Mouth (outer lips) landmarks for yawn detection
UPPER_LIP = [13]    # Top of upper lip
LOWER_LIP = [14]    # Bottom of lower lip
LEFT_MOUTH = [78]   # Left corner of mouth
RIGHT_MOUTH = [308] # Right corner of mouth

# Full mouth landmarks for MAR calculation
MOUTH_LANDMARKS = [61, 291, 13, 14, 81, 178, 311, 402]


# ============================================================
# NIGHT MODE PROCESSOR
# ============================================================

class NightModeProcessor:
    """
    Handles low-light / night driving frame enhancement.
    
    Uses CLAHE (Contrast Limited Adaptive Histogram Equalization)
    and gamma correction to brighten dark frames so that
    MediaPipe can detect faces and eyes even in low light.
    """
    
    def __init__(self):
        self.is_night_mode = False
        self.manual_override = None  # None = auto, True = forced on, False = forced off
        self.avg_brightness = 255
        self.brightness_history = deque(maxlen=30)  # Smooth over ~1 second
        
        # Pre-build CLAHE object
        self.clahe = cv2.createCLAHE(
            clipLimit=Config.NIGHT_MODE_CLAHE_CLIP,
            tileGridSize=Config.NIGHT_MODE_CLAHE_GRID
        )
        
        # Pre-build gamma lookup table
        self.gamma_table = self._build_gamma_table(Config.NIGHT_MODE_GAMMA)
    
    def _build_gamma_table(self, gamma):
        """Build a lookup table for fast gamma correction."""
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype("uint8")
        return table
    
    def measure_brightness(self, frame):
        """Measure the average brightness of a frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg = np.mean(gray)
        self.brightness_history.append(avg)
        self.avg_brightness = np.mean(self.brightness_history)
        return self.avg_brightness
    
    def should_enable_night_mode(self):
        """Determine if night mode should be active."""
        if self.manual_override is not None:
            return self.manual_override
        if not Config.NIGHT_MODE_AUTO:
            return False
        return self.avg_brightness < Config.NIGHT_MODE_BRIGHTNESS_THRESHOLD
    
    def enhance_frame(self, frame):
        """
        Apply low-light enhancement to a frame.
        
        Pipeline:
        1. Convert to LAB color space
        2. Apply CLAHE to the L (lightness) channel
        3. Convert back to BGR
        4. Apply gamma correction to brighten dark areas
        
        Returns:
            Enhanced frame (same shape as input)
        """
        # Step 1: CLAHE on luminance channel (preserves color)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to lightness channel
        l_enhanced = self.clahe.apply(l_channel)
        
        # Merge back
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # Step 2: Gamma correction to brighten dark regions
        enhanced = cv2.LUT(enhanced, self.gamma_table)
        
        return enhanced
    
    def process(self, frame):
        """
        Main processing: measure brightness, decide night mode,
        and enhance if needed.
        
        Returns:
            (processed_frame, display_frame, is_night_mode)
            - processed_frame: enhanced frame for MediaPipe processing
            - display_frame: frame to show on screen (slightly enhanced for visibility)
            - is_night_mode: whether night mode is active
        """
        self.measure_brightness(frame)
        self.is_night_mode = self.should_enable_night_mode()
        
        if self.is_night_mode:
            enhanced = self.enhance_frame(frame)
            return enhanced, enhanced.copy(), True
        else:
            return frame, frame.copy(), False
    
    def toggle_manual(self):
        """Cycle through: Auto → Forced ON → Forced OFF → Auto."""
        if self.manual_override is None:
            self.manual_override = True
            return "NIGHT MODE: FORCED ON"
        elif self.manual_override is True:
            self.manual_override = False
            return "NIGHT MODE: FORCED OFF"
        else:
            self.manual_override = None
            return "NIGHT MODE: AUTO"


# ============================================================
# CORE FUNCTIONS
# ============================================================

def compute_ear(eye_landmarks):
    """
    Compute the Eye Aspect Ratio (EAR).
    
    The EAR formula:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    
    Where p1-p6 are the 6 eye landmark points:
        p1 = outer corner, p4 = inner corner (horizontal)
        p2, p3 = upper lid points
        p5, p6 = lower lid points
    
    EAR ≈ 0.3 when eye is open
    EAR ≈ 0.05 when eye is closed
    
    Args:
        eye_landmarks: numpy array of shape (6, 2) with eye coordinates
    
    Returns:
        float: Eye Aspect Ratio value
    """
    # Compute euclidean distances between vertical eye landmarks
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])  # p2 - p6
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])  # p3 - p5
    
    # Compute euclidean distance between horizontal eye landmarks
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])  # p1 - p4
    
    # Compute EAR
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear


def compute_mar(mouth_landmarks):
    """
    Compute the Mouth Aspect Ratio (MAR) for yawn detection.
    
    MAR = vertical_distance / horizontal_distance
    
    High MAR = mouth wide open (yawning)
    Low MAR = mouth closed
    
    Args:
        mouth_landmarks: numpy array with mouth coordinates
        
    Returns:
        float: Mouth Aspect Ratio value
    """
    # Vertical distances
    A = dist.euclidean(mouth_landmarks[2], mouth_landmarks[3])  # Upper to lower lip
    B = dist.euclidean(mouth_landmarks[4], mouth_landmarks[7])  # Additional vertical
    C = dist.euclidean(mouth_landmarks[5], mouth_landmarks[6])  # Additional vertical
    
    # Horizontal distance
    D = dist.euclidean(mouth_landmarks[0], mouth_landmarks[1])  # Mouth width
    
    if D == 0:
        return 0.0
    mar = (A + B + C) / (2.0 * D)
    return mar


def play_alert_sound():
    """Play a single alert beep in a non-blocking way."""
    def _play():
        try:
            if ALERT_METHOD == "winsound":
                winsound.Beep(Config.ALERT_FREQUENCY, Config.ALERT_DURATION_MS)
            else:
                print("\a")  # Terminal bell as fallback
        except Exception:
            pass
    
    thread = threading.Thread(target=_play, daemon=True)
    thread.start()


def play_triple_beep():
    """Play 3 short beeps to alert driver to remove goggles/sunglasses."""
    def _play():
        try:
            if ALERT_METHOD == "winsound":
                for i in range(3):
                    winsound.Beep(Config.EYES_COVERED_BEEP_FREQ, Config.EYES_COVERED_BEEP_MS)
                    if i < 2:
                        time.sleep(Config.EYES_COVERED_BEEP_PAUSE / 1000.0)
            else:
                for i in range(3):
                    print("\a")
                    if i < 2:
                        time.sleep(0.3)
        except Exception:
            pass
    
    thread = threading.Thread(target=_play, daemon=True)
    thread.start()


def get_landmark_coords(face_landmarks, indices, frame_w, frame_h):
    """
    Extract specific landmark coordinates from MediaPipe face mesh results.
    
    Args:
        face_landmarks: MediaPipe face landmarks object
        indices: list of landmark indices to extract
        frame_w: frame width for denormalization
        frame_h: frame height for denormalization
    
    Returns:
        numpy array of (x, y) coordinates
    """
    coords = []
    for idx in indices:
        lm = face_landmarks.landmark[idx]
        x = int(lm.x * frame_w)
        y = int(lm.y * frame_h)
        coords.append((x, y))
    return np.array(coords)


# ============================================================
# DROWSINESS DETECTOR CLASS
# ============================================================

class DrowsinessDetector:
    """
    Main drowsiness detection engine.
    
    Tracks EAR and MAR over time, detects microsleeps, 
    drowsiness, and yawning. Provides alert signals.
    """
    
    def __init__(self):
        # Counters
        self.ear_counter = 0          # Consecutive frames with low EAR
        self.mar_counter = 0          # Consecutive frames with high MAR
        self.blink_counter = 0        # Total blinks detected
        self.microsleep_counter = 0   # Microsleeps detected
        self.drowsy_alerts = 0        # Full drowsiness alerts
        self.yawn_counter = 0         # Yawns detected
        
        # State
        self.is_drowsy = False
        self.is_yawning = False
        self.is_microsleep = False
        self.eye_was_closed = False
        
        # --- Eyes Covered / Goggles State ---
        self.eyes_covered_counter = 0       # Consecutive frames with face but very low EAR
        self.is_eyes_covered = False        # Currently detected as covered
        self.eyes_covered_alerted = False   # Already played the 3-beep alert
        self.last_goggles_alert_time = 0    # Timestamp of last goggles alert
        self.eyes_covered_ear_buffer = deque(maxlen=60)  # Recent EAR buffer for variance check
        self.goggles_alert_count = 0        # Total goggles alerts this session
        
        # History for smoothing and analysis
        self.ear_history = deque(maxlen=100)
        self.mar_history = deque(maxlen=100)
        
        # Timing
        self.start_time = time.time()
        self.last_alert_time = 0
        self.alert_cooldown = 3.0  # Seconds between alerts
        
        # Session stats
        self.session_start = datetime.now()
    
    def update(self, ear, mar, face_detected=False):
        """
        Update the detector with new EAR and MAR values.
        
        Args:
            ear: current Eye Aspect Ratio
            mar: current Mouth Aspect Ratio
            face_detected: whether a face was found in this frame
            
        Returns:
            dict with current status and alerts
        """
        self.ear_history.append(ear)
        self.mar_history.append(mar)
        
        alert_triggered = False
        goggles_alert_triggered = False
        status = "AWAKE"
        
        # ============================================================
        # --- EYES COVERED / GOGGLES DETECTION (checked FIRST) ---
        # ============================================================
        # Logic: If face IS detected but EAR is abnormally low with
        # near-zero variance over many frames, the eyes are likely
        # covered by sunglasses/goggles (not just closed).
        # A drowsy person's EAR fluctuates; covered eyes stay flat.
        # ============================================================
        if face_detected and ear < Config.EYES_COVERED_EAR_THRESHOLD:
            self.eyes_covered_ear_buffer.append(ear)
            self.eyes_covered_counter += 1
            
            # Check if we have enough frames to determine coverage
            if self.eyes_covered_counter >= Config.EYES_COVERED_FRAMES:
                # Compute variance of recent EAR values
                if len(self.eyes_covered_ear_buffer) >= 30:
                    ear_variance = np.var(list(self.eyes_covered_ear_buffer))
                    
                    # Very low variance = eyes are blocked, not blinking
                    if ear_variance < Config.EYES_COVERED_VARIANCE_MAX:
                        self.is_eyes_covered = True
                        status = "EYES_COVERED"
                        
                        # Play triple beep with cooldown
                        current_time = time.time()
                        if current_time - self.last_goggles_alert_time > Config.EYES_COVERED_COOLDOWN:
                            goggles_alert_triggered = True
                            self.goggles_alert_count += 1
                            self.last_goggles_alert_time = current_time
                            play_triple_beep()
                            timestamp = datetime.now().strftime("%H:%M:%S")
                            print(f"[{timestamp}] *** EYES COVERED! Please remove sunglasses/goggles ***"
                                  f" (EAR={ear:.3f}, var={ear_variance:.5f}, alert #{self.goggles_alert_count})")
        else:
            # Eyes are visible again — reset goggles state
            if self.is_eyes_covered:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{timestamp}] [OK] Eyes visible again — resuming normal detection")
            self.eyes_covered_counter = 0
            self.is_eyes_covered = False
            self.eyes_covered_alerted = False
            self.eyes_covered_ear_buffer.clear()
        
        # ============================================================
        # --- NORMAL DROWSINESS DETECTION (skip if eyes are covered) ---
        # ============================================================
        if not self.is_eyes_covered:
            # --- Eye Closure Detection ---
            if ear < Config.EAR_THRESHOLD:
                self.ear_counter += 1
                
                # Microsleep detection (shorter closure)
                if self.ear_counter >= Config.MICROSLEEP_FRAMES and not self.is_microsleep:
                    self.is_microsleep = True
                    self.microsleep_counter += 1
                    status = "MICROSLEEP"
                
                # Full drowsiness detection
                if self.ear_counter >= Config.EAR_CONSEC_FRAMES:
                    self.is_drowsy = True
                    status = "DROWSY"
                    
                    # Trigger alert with cooldown
                    current_time = time.time()
                    if current_time - self.last_alert_time > self.alert_cooldown:
                        alert_triggered = True
                        self.drowsy_alerts += 1
                        self.last_alert_time = current_time
                        play_alert_sound()
            else:
                # Eye opened — check if this was a blink
                if self.eye_was_closed and self.ear_counter >= 2 and self.ear_counter < Config.MICROSLEEP_FRAMES:
                    self.blink_counter += 1
                
                # Reset
                self.ear_counter = 0
                self.is_drowsy = False
                self.is_microsleep = False
            
            self.eye_was_closed = ear < Config.EAR_THRESHOLD
            
            # --- Yawn Detection ---
            if mar > Config.MAR_THRESHOLD:
                self.mar_counter += 1
                
                if self.mar_counter >= Config.MAR_CONSEC_FRAMES:
                    if not self.is_yawning:
                        self.yawn_counter += 1
                    self.is_yawning = True
                    if status == "AWAKE":
                        status = "YAWNING"
            else:
                self.mar_counter = 0
                self.is_yawning = False
        
        # --- Compute drowsiness score (0-100) ---
        drowsiness_score = self._compute_drowsiness_score()
        
        return {
            "status": status,
            "alert": alert_triggered,
            "goggles_alert": goggles_alert_triggered,
            "eyes_covered": self.is_eyes_covered,
            "ear": ear,
            "mar": mar,
            "ear_counter": self.ear_counter,
            "mar_counter": self.mar_counter,
            "blinks": self.blink_counter,
            "microsleeps": self.microsleep_counter,
            "drowsy_alerts": self.drowsy_alerts,
            "yawns": self.yawn_counter,
            "goggles_alerts": self.goggles_alert_count,
            "drowsiness_score": drowsiness_score,
        }
    
    def _compute_drowsiness_score(self):
        """
        Compute an overall drowsiness score (0-100) based on recent history.
        
        Factors:
        - Recent average EAR (lower = more drowsy)
        - Blink frequency (higher can indicate fatigue)
        - Microsleep count
        - Yawn count
        """
        if len(self.ear_history) < 10:
            return 0
        
        # Average EAR over recent frames
        recent_ear = np.mean(list(self.ear_history)[-30:])
        baseline_ear = 0.30  # Normal open-eye EAR
        ear_score = max(0, min(50, (baseline_ear - recent_ear) / baseline_ear * 50))
        
        # Microsleep contribution
        microsleep_score = min(30, self.microsleep_counter * 10)
        
        # Yawn contribution
        yawn_score = min(20, self.yawn_counter * 5)
        
        total = ear_score + microsleep_score + yawn_score
        return min(100, int(total))
    
    def reset(self):
        """Reset all counters."""
        self.__init__()
    
    def get_session_duration(self):
        """Get formatted session duration."""
        elapsed = time.time() - self.start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        return f"{mins:02d}:{secs:02d}"


# ============================================================
# HUD (Heads-Up Display) RENDERER
# ============================================================

def draw_hud(frame, result, detector):
    """
    Draw a professional heads-up display on the frame.
    
    Shows:
    - Current status with color coding
    - EAR and MAR real-time values
    - Drowsiness score bar
    - Session statistics
    """
    h, w = frame.shape[:2]
    
    # Determine colors based on status
    status = result["status"]
    if status == "EYES_COVERED":
        status_color = Config.HUD_COLOR_GOGGLES
        border_color = Config.HUD_COLOR_GOGGLES
    elif status == "DROWSY":
        status_color = Config.HUD_COLOR_ALERT
        border_color = Config.HUD_COLOR_ALERT
    elif status in ("MICROSLEEP", "YAWNING"):
        status_color = Config.HUD_COLOR_WARNING
        border_color = Config.HUD_COLOR_WARNING
    else:
        status_color = Config.HUD_COLOR_NORMAL
        border_color = Config.HUD_COLOR_NORMAL
    
    # --- Top-left: Status Panel ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (280, 200), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Status text
    cv2.putText(frame, f"Status: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    
    # EAR value with bar
    ear_val = result["ear"]
    cv2.putText(frame, f"EAR: {ear_val:.3f}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # EAR bar
    bar_width = int(ear_val * 400)
    bar_color = Config.HUD_COLOR_NORMAL if ear_val >= Config.EAR_THRESHOLD else Config.HUD_COLOR_ALERT
    cv2.rectangle(frame, (130, 57), (130 + min(bar_width, 140), 72), bar_color, -1)
    cv2.rectangle(frame, (130, 57), (270, 72), (100, 100, 100), 1)
    # Threshold line on bar
    thresh_x = 130 + int(Config.EAR_THRESHOLD * 400)
    cv2.line(frame, (thresh_x, 55), (thresh_x, 74), (0, 255, 255), 2)
    
    # MAR value
    mar_val = result["mar"]
    cv2.putText(frame, f"MAR: {mar_val:.3f}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Drowsiness Score
    score = result["drowsiness_score"]
    score_color = Config.HUD_COLOR_NORMAL
    if score > 30:
        score_color = Config.HUD_COLOR_WARNING
    if score > 60:
        score_color = Config.HUD_COLOR_ALERT
    
    cv2.putText(frame, f"Drowsiness: {score}%", (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, score_color, 1)
    # Score bar
    cv2.rectangle(frame, (160, 112), (160 + score, 127), score_color, -1)
    cv2.rectangle(frame, (160, 112), (260, 127), (100, 100, 100), 1)
    
    # Statistics
    cv2.putText(frame, f"Blinks: {result['blinks']}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Microsleeps: {result['microsleeps']}", (140, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Yawns: {result['yawns']}", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Alerts: {result['drowsy_alerts']}", (140, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"Session: {detector.get_session_duration()}", (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    
    # --- Top-right: Controls hint ---
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (w - 200, 10), (w - 10, 85), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, "Q: Quit", (w - 190, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(frame, "R: Reset", (w - 190, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(frame, "+/-: Sensitivity", (w - 190, 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(frame, f"Thresh: {Config.EAR_THRESHOLD:.2f}", (w - 190, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # --- Night Mode indicator (bottom-left) ---
    night_info = result.get("night_mode_info", {})
    if night_info.get("is_night_mode", False):
        brightness = night_info.get("brightness", 0)
        mode_str = night_info.get("mode_str", "AUTO")
        
        # Night mode badge
        overlay_night = frame.copy()
        cv2.rectangle(overlay_night, (10, h - 55), (210, h - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay_night, 0.6, frame, 0.4, 0, frame)
        
        # Moon icon text + label
        cv2.putText(frame, f"NIGHT MODE ({mode_str})", (18, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, Config.HUD_COLOR_NIGHT, 1)
        cv2.putText(frame, f"Brightness: {brightness:.0f}/255", (18, h - 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    # --- Full-screen ALERT overlay ---
    if status == "EYES_COVERED":
        # Flashing magenta border for goggles warning
        if int(time.time() * 3) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), Config.HUD_COLOR_GOGGLES, 8)
        
        # Large goggles warning — line 1
        goggle_text1 = "EYES COVERED!"
        text_size1 = cv2.getTextSize(goggle_text1, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x1 = (w - text_size1[0]) // 2
        
        # Dark background panel for both lines
        cv2.rectangle(frame, (text_x1 - 20, h - 110), (text_x1 + text_size1[0] + 20, h - 30),
                      (100, 0, 100), -1)
        cv2.putText(frame, goggle_text1, (text_x1, h - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        # Line 2 — instruction
        goggle_text2 = "Please remove sunglasses/goggles"
        text_size2 = cv2.getTextSize(goggle_text2, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x2 = (w - text_size2[0]) // 2
        cv2.putText(frame, goggle_text2, (text_x2, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    elif status == "DROWSY":
        # Flashing red border
        if int(time.time() * 4) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        
        # Large alert text
        alert_text = "!! DROWSINESS ALERT !!"
        text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        
        # Dark background for alert text
        cv2.rectangle(frame, (text_x - 15, h - 80), (text_x + text_size[0] + 15, h - 35), 
                      (0, 0, 150), -1)
        cv2.putText(frame, alert_text, (text_x, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    elif status == "MICROSLEEP":
        warning_text = "! MICROSLEEP DETECTED !"
        text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (w - text_size[0]) // 2
        cv2.rectangle(frame, (text_x - 10, h - 65), (text_x + text_size[0] + 10, h - 35),
                      (0, 100, 200), -1)
        cv2.putText(frame, warning_text, (text_x, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    elif status == "YAWNING":
        yawn_text = "* Yawning Detected *"
        text_size = cv2.getTextSize(yawn_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        cv2.rectangle(frame, (text_x - 10, h - 60), (text_x + text_size[0] + 10, h - 35),
                      (0, 130, 180), -1)
        cv2.putText(frame, yawn_text, (text_x, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Border color indicator
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 2)
    
    return frame


def draw_eye_landmarks(frame, landmarks, color=(0, 255, 0)):
    """Draw eye landmark points and contour on the frame."""
    for (x, y) in landmarks:
        cv2.circle(frame, (x, y), 2, color, -1)
    
    # Draw eye contour
    pts = landmarks.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], True, color, 1)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Main application entry point."""
    
    print("=" * 60)
    print("  DRIVER DROWSINESS DETECTION SYSTEM (EAR-Based)")
    print("  Using MediaPipe Face Mesh + OpenCV")
    print("  + Night Mode + Goggles Detection")
    print("=" * 60)
    print()
    print(f"  EAR Threshold:     {Config.EAR_THRESHOLD}")
    print(f"  Alert after:       {Config.EAR_CONSEC_FRAMES} consecutive frames")
    print(f"  MAR Threshold:     {Config.MAR_THRESHOLD}")
    print(f"  Camera Index:      {Config.CAMERA_INDEX}")
    print(f"  Night Mode:        {'Auto' if Config.NIGHT_MODE_AUTO else 'Manual'}")
    print(f"  Night Threshold:   Brightness < {Config.NIGHT_MODE_BRIGHTNESS_THRESHOLD}")
    print()
    print("  Controls:")
    print("    q     - Quit")
    print("    r     - Reset counters")
    print("    +/-   - Adjust EAR threshold")
    print("    n     - Toggle night mode (Auto / ON / OFF)")
    print()
    
    # --- Initialize MediaPipe Face Mesh ---
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,      # Enables iris landmarks for better accuracy
        min_detection_confidence=Config.DAY_MODE_DETECTION_CONF,
        min_tracking_confidence=Config.DAY_MODE_TRACKING_CONF,
    )
    
    # Also create a night-mode face mesh with lower confidence thresholds
    face_mesh_night = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=Config.NIGHT_MODE_DETECTION_CONF,
        min_tracking_confidence=Config.NIGHT_MODE_TRACKING_CONF,
    )
    
    # --- Initialize Camera ---
    print("[INFO] Starting camera...")
    cap = cv2.VideoCapture(Config.CAMERA_INDEX)
    
    if not cap.isOpened():
        print("[ERROR] Could not open camera!")
        print("  - Check if another application is using the camera")
        print("  - Try changing CAMERA_INDEX in Config")
        sys.exit(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
    
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {actual_w}x{actual_h}")
    
    # --- Initialize Detector ---
    detector = DrowsinessDetector()
    
    # --- Initialize Night Mode Processor ---
    night_processor = NightModeProcessor()
    
    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    fps = 0
    
    print("[INFO] Detection started. Press 'q' to quit.")
    print("-" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from camera")
                break
            
            # Flip horizontally for mirror effect (more natural)
            frame = cv2.flip(frame, 1)
            
            h, w = frame.shape[:2]
            
            # --- Night Mode Processing ---
            processed_frame, display_frame, is_night = night_processor.process(frame)
            
            # Use the enhanced frame for display if night mode is active
            if is_night:
                frame = display_frame
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            
            # Use the appropriate face mesh (lower confidence at night)
            active_mesh = face_mesh_night if is_night else face_mesh
            results = active_mesh.process(rgb_frame)
            
            ear = 0.0
            mar = 0.0
            face_detected = False
            
            if results.multi_face_landmarks:
                face_detected = True
                for face_landmarks in results.multi_face_landmarks:
                    # --- Extract Eye Landmarks ---
                    left_eye = get_landmark_coords(face_landmarks, LEFT_EYE, w, h)
                    right_eye = get_landmark_coords(face_landmarks, RIGHT_EYE, w, h)
                    
                    # --- Compute EAR ---
                    left_ear = compute_ear(left_eye)
                    right_ear = compute_ear(right_eye)
                    ear = (left_ear + right_ear) / 2.0
                    
                    # --- Extract Mouth Landmarks ---
                    mouth = get_landmark_coords(face_landmarks, MOUTH_LANDMARKS, w, h)
                    
                    # --- Compute MAR ---
                    mar = compute_mar(mouth)
                    
                    # --- Draw Landmarks ---
                    if Config.SHOW_LANDMARKS:
                        # Color based on EAR state
                        if detector.is_eyes_covered:
                            eye_color = Config.HUD_COLOR_GOGGLES
                        elif ear >= Config.EAR_THRESHOLD:
                            eye_color = Config.HUD_COLOR_NORMAL
                        else:
                            eye_color = Config.HUD_COLOR_ALERT
                        draw_eye_landmarks(frame, left_eye, eye_color)
                        draw_eye_landmarks(frame, right_eye, eye_color)
                        
                        # Draw mouth landmarks
                        mouth_color = Config.HUD_COLOR_WARNING if mar > Config.MAR_THRESHOLD else (200, 200, 200)
                        for (mx, my) in mouth:
                            cv2.circle(frame, (mx, my), 2, mouth_color, -1)
            else:
                # No face detected
                cv2.putText(frame, "No face detected", (w // 2 - 100, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # --- Update Detector (pass face_detected flag) ---
            result = detector.update(ear, mar, face_detected=face_detected)
            
            # --- Inject night mode info into result for HUD ---
            result["night_mode_info"] = {
                "is_night_mode": night_processor.is_night_mode,
                "brightness": night_processor.avg_brightness,
                "mode_str": "AUTO" if night_processor.manual_override is None else
                            ("ON" if night_processor.manual_override else "OFF"),
            }
            
            # --- Draw HUD ---
            if Config.SHOW_METRICS:
                frame = draw_hud(frame, result, detector)
            
            # --- FPS Counter ---
            fps_frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_start_time = time.time()
            
            cv2.putText(frame, f"FPS: {fps:.0f}", (w - 100, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # --- Console logging for alerts ---
            if result["alert"]:
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"[{timestamp}] !! DROWSINESS ALERT !! "
                      f"(EAR={ear:.3f}, Score={result['drowsiness_score']}%, "
                      f"Alert #{result['drowsy_alerts']})")
            
            # --- Display ---
            cv2.imshow("Driver Drowsiness Detector (EAR)", frame)
            
            # --- Handle keyboard input ---
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                detector.reset()
                print("[INFO] Counters reset")
            elif key == ord('+') or key == ord('='):
                Config.EAR_THRESHOLD = min(0.35, Config.EAR_THRESHOLD + 0.01)
                print(f"[INFO] EAR threshold increased to {Config.EAR_THRESHOLD:.2f}")
            elif key == ord('-'):
                Config.EAR_THRESHOLD = max(0.10, Config.EAR_THRESHOLD - 0.01)
                print(f"[INFO] EAR threshold decreased to {Config.EAR_THRESHOLD:.2f}")
            elif key == ord('n'):
                msg = night_processor.toggle_manual()
                print(f"[INFO] {msg}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # --- Cleanup ---
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()
        face_mesh_night.close()
        
        # --- Print Session Summary ---
        print()
        print("=" * 60)
        print("  SESSION SUMMARY")
        print("=" * 60)
        print(f"  Duration:         {detector.get_session_duration()}")
        print(f"  Total Blinks:     {detector.blink_counter}")
        print(f"  Microsleeps:      {detector.microsleep_counter}")
        print(f"  Drowsy Alerts:    {detector.drowsy_alerts}")
        print(f"  Yawns:            {detector.yawn_counter}")
        print(f"  Goggles Alerts:   {detector.goggles_alert_count}")
        print(f"  Final EAR Thresh: {Config.EAR_THRESHOLD:.2f}")
        print("=" * 60)


if __name__ == "__main__":
    main()