import cv2 # Camera and interface
import mediapipe as mp # Fingers tracking
import numpy as np
from collections import deque, Counter
import time
import threading # Recognize voice and sound
import queue # Recognize voice and sound
import json
import re

# ─── Optional imports (clear error reporting if missing) ──────────────────────────
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("[WARNING] pyttsx3 is not installed. TTS disabled. Run: pip install pyttsx3")

try:
    import speech_recognition as sr
    STT_AVAILABLE = True
except ImportError:
    STT_AVAILABLE = False
    print("[WARNING] SpeechRecognition is not installed. STT disabled. Run: pip install SpeechRecognition")
# This part to test out these libraries are downloaded or not

# ─── MediaPipe Setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ─── Landmark Indices (To define the finger positions) ───────────────────────────────────────────────────
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# ═══════════════════════════════════════════════════════════════════════════════
#  FINGER STATE & GESTURE CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════
class FingerState:
    @staticmethod
    def is_finger_up(landmarks, finger_tip_idx, finger_pip_idx, hand_label="Right"):
        tip = landmarks[finger_tip_idx]
        pip = landmarks[finger_pip_idx]
        return tip.y < pip.y

    @staticmethod
    def is_thumb_up(landmarks, hand_label="Right"):
        tip = landmarks[THUMB_TIP]
        ip  = landmarks[THUMB_IP]
        if hand_label == "Right":
            return tip.x < ip.x
        else:
            return tip.x > ip.x

    @staticmethod
    def get_finger_states(landmarks, hand_label="Right"):
        thumb  = int(FingerState.is_thumb_up(landmarks, hand_label))
        index  = int(FingerState.is_finger_up(landmarks, INDEX_TIP,  INDEX_PIP))
        middle = int(FingerState.is_finger_up(landmarks, MIDDLE_TIP, MIDDLE_PIP))
        ring   = int(FingerState.is_finger_up(landmarks, RING_TIP,   RING_PIP))
        pinky  = int(FingerState.is_finger_up(landmarks, PINKY_TIP,  PINKY_PIP))
        return (thumb, index, middle, ring, pinky)

class GestureClassifier:
    ALPHABET = {
        (0, 1, 0, 0, 0): ("D", "Letter D"),
        (0, 1, 1, 0, 0): ("V", "Letter V"),
        (0, 1, 1, 1, 0): ("W", "Letter W"),
        (1, 0, 0, 0, 0): ("A", "Letter A"),
        (0, 0, 0, 0, 1): ("I", "Letter I"),
        (1, 0, 0, 0, 1): ("Y", "Letter Y"),
        (1, 1, 0, 0, 0): ("L", "Letter L"),
        (0, 1, 0, 0, 1): ("H", "Letter H"),
    }
    WORD_GESTURES = {
        "THUMBS_UP":   ("OK",    "Agree"),
        "THUMBS_DOWN": ("NO",    "Disagree"),
        "OPEN_HAND":   ("HELLO", "Hello"),
        "FIST":        ("YES",   "Yes"),
        "PEACE":       ("PEACE", "Peace"),
        "POINT_UP":    ("ONE",   "One"),
        "PINKY":       ("CALL",  "Phone call"),
        "ROCK":        ("ROCK",  "Rock on!"),
    }

    @classmethod
    def classify_numbers_multi(cls, multi_hand_landmarks, multi_handedness):
        """ Calculate total fingers of hands """
        total_fingers = 0
        for hand_lm, hand_info in zip(multi_hand_landmarks, multi_handedness):
            hand_label = hand_info.classification[0].label
            states = FingerState.get_finger_states(hand_lm.landmark, hand_label)
            total_fingers += sum(states)
            
        desc = f"Number {total_fingers}" if total_fingers > 0 else "Number 0"
        return (str(total_fingers), str(total_fingers), desc, 0.95)

    @classmethod
    def classify(cls, landmarks, mode, hand_label="Right"):
        states = FingerState.get_finger_states(landmarks, hand_label)
        thumb, index, middle, ring, pinky = states

        if mode == "Words":
            word_result = cls._classify_word(thumb, index, middle, ring, pinky, landmarks)
            if word_result:
                return word_result
        elif mode == "Alphabet":
            if states in cls.ALPHABET:
                label, desc = cls.ALPHABET[states]
                return (label, label, desc, 0.85)

        return ("?", "Unknown", "Unknown gesture", 0.0)

    @classmethod
    def _classify_word(cls, thumb, index, middle, ring, pinky, landmarks):
        if (thumb, index, middle, ring, pinky) == (1, 0, 0, 0, 0):
            tip   = landmarks[THUMB_TIP]
            wrist = landmarks[WRIST]
            if tip.y < wrist.y - 0.2:
                g = cls.WORD_GESTURES["THUMBS_UP"]
                return ("THUMBS_UP", g[0], g[1], 0.92)
            elif tip.y > wrist.y + 0.01:
                g = cls.WORD_GESTURES["THUMBS_DOWN"]
                return ("THUMBS_DOWN", g[0], g[1], 0.90)
        if (thumb, index, middle, ring, pinky) == (1, 1, 1, 1, 1):
            g = cls.WORD_GESTURES["OPEN_HAND"]
            return ("OPEN_HAND", g[0], g[1], 0.95)
        if (thumb, index, middle, ring, pinky) == (0, 1, 1, 0, 0):
            g = cls.WORD_GESTURES["PEACE"]
            return ("PEACE", g[0], g[1], 0.93)
        if (thumb, index, middle, ring, pinky) == (0, 1, 0, 0, 0):
            g = cls.WORD_GESTURES["POINT_UP"]
            return ("POINT_UP", g[0], g[1], 0.91)
        if (thumb, index, middle, ring, pinky) == (0, 0, 0, 0, 0):
            g = cls.WORD_GESTURES["FIST"]
            return ("FIST", g[0], g[1], 0.88)
        if (thumb, index, middle, ring, pinky) == (1, 0, 0, 0, 1):
            g = cls.WORD_GESTURES["PINKY"]
            return ("PINKY", g[0], g[1], 0.90)
        if (thumb, index, middle, ring, pinky) == (1, 1, 0, 0, 1):
            g = cls.WORD_GESTURES["ROCK"]
            return ("ROCK", g[0], g[1], 0.90)
        return None

class SmoothingBuffer:
    def __init__(self, buffer_size=10):
        self.buffer = deque(maxlen=buffer_size)
        self.last_gesture = None
        self.stable_count = 0
        self.STABLE_THRESHOLD = 5

    def update(self, gesture_key):
        self.buffer.append(gesture_key)
        if len(self.buffer) >= 3:
            most_common = Counter(self.buffer).most_common(1)[0][0]
            if most_common == self.last_gesture:
                self.stable_count += 1
            else:
                self.stable_count = 0
                self.last_gesture = most_common
            return most_common, self.stable_count >= self.STABLE_THRESHOLD
        return gesture_key, False

# ═══════════════════════════════════════════════════════════════════════════════
#  ENGINES: TTS, STT, AI
# ═══════════════════════════════════════════════════════════════════════════════
class TTSEngine:
    def __init__(self):
        self.enabled = TTS_AVAILABLE
        self._engine = None
        self._queue = queue.Queue()
        self._thread = None
        if self.enabled: self._init_engine()

    def _init_engine(self):
        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty('rate', 160)
            self._engine.setProperty('volume', 0.9)
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        except Exception:
            self.enabled = False

    def _worker(self):
        while True:
            text = self._queue.get()
            if text is None: break
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception: pass

    def speak(self, text):
        if self.enabled and text.strip():
            while not self._queue.empty():
                try: self._queue.get_nowait()
                except queue.Empty: break
            self._queue.put(text)

    def stop(self):
        if self._thread and self.enabled:
            self._queue.put(None)

class STTEngine:
    def __init__(self, on_result_callback):
        self.enabled = STT_AVAILABLE
        self.is_listening = False
        self.on_result = on_result_callback
        self._thread = None
        self.amplitude = 0.0
        self._stop_flag = threading.Event()
        if self.enabled:
            self.recognizer = sr.Recognizer()
            self.recognizer.energy_threshold = 300
            self.recognizer.dynamic_energy_threshold = True

    def start_listening(self):
        if not self.enabled or self.is_listening: return
        self.is_listening = True
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop_listening(self):
        self.is_listening = False
        self._stop_flag.set()

    def _listen_loop(self):
        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            while not self._stop_flag.is_set():
                try:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=8)
                    raw = np.frombuffer(audio.frame_data, dtype=np.int16).astype(float)
                    self.amplitude = min(1.0, np.abs(raw).mean() / 3000.0)
                    text = self.recognizer.recognize_google(audio, language="en-US")
                    if text: self.on_result(text)
                except sr.WaitTimeoutError:
                    # Bỏ qua lỗi timeout khi không ai nói gì
                    self.amplitude = max(0.0, self.amplitude - 0.05)
                except Exception as e:
                    # In các lỗi thực sự ra terminal để debug
                    if str(e):
                        print(f"[STT Error] {e}")
                    self.amplitude = max(0.0, self.amplitude - 0.05)
        self.amplitude = 0.0

# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS & RENDERERS
# ═══════════════════════════════════════════════════════════════════════════════
QUICK_PHRASES = {
    '1': "My name is ", '2': "I live in ", '3': "My relative phone number is " , '4': "I want ",
    '5': "Help me", '6': "Thank you", '7': "I don't understand",
    '8': "Please wait", '9': "I need doctor", '0': "I'm fine",
}

class WaveRenderer:
    def __init__(self, num_bars=30):
        self.num_bars = num_bars
        self.history = deque([0.0] * num_bars, maxlen=num_bars)
        self.phase = 0.0

    def draw(self, frame, x, y, w, h, amplitude, color=(0, 200, 120)):
        self.phase += 0.15
        noise = np.random.uniform(-0.05, 0.05, self.num_bars)
        wave = np.clip((amplitude + noise) * (0.5 + 0.5 * np.sin(np.linspace(0, 2 * np.pi, self.num_bars) + self.phase)), 0, 1)
        bar_w = max(2, w // self.num_bars - 2)
        for i, val in enumerate(wave):
            bar_h = int(val * h)
            bx, by = x + i * (bar_w + 2), y + (h - bar_h) // 2
            cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), color, -1)

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION (DUAL WINDOW MODE)
# ═══════════════════════════════════════════════════════════════════════════════
class SignLanguageDualApp:
    COLORS = {
        "bg_dark":      (15, 18, 25),
        "accent":       (0, 200, 120),
        "accent2":      (255, 140, 0),
        "text_white":   (240, 240, 240),
        "text_gray":    (150, 150, 170),
        "success":      (50, 200, 100),
        "warning":      (0, 165, 255),
        "danger":       (60, 60, 220),
        "panel_bg":     (30, 35, 45),
    }

    def __init__(self, camera_index=0, max_hands=2):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.hands = mp_hands.Hands(max_num_hands=max_hands, min_detection_confidence=0.7, min_tracking_confidence=0.5)
        self.smoother = SmoothingBuffer(buffer_size=12)
        
        # State Data
        self.deaf_sentence = []
        self.last_added_time = 0
        self.speaker_history = deque(maxlen=6)
        self.speaker_text = ""
        self.final_deaf_message = ""

        self.modes = ["Alphabet", "Words", "Numbers"]
        self.current_mode_idx = 0

        # Sub-systems
        self.tts = TTSEngine()
        self.stt = STTEngine(on_result_callback=self._on_stt_result)
        # TẮT AI: Bỏ khởi tạo AI corrector
        # self.ai_correct = AIGrammarCorrector()
        self.wave = WaveRenderer(num_bars=35)
        
        self.stt_active = False
        self.typing_mode = False
        self.typing_buf = ""
        # TẮT AI: Reset hoặc bỏ các biến trạng thái AI
        self.ai_result = ""
        self.ai_pending = False
        self.show_phrases = False

        # Windows setup
        cv2.namedWindow("Deaf Interface", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Speaker Interface", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Deaf Interface", 1000, 562)
        cv2.resizeWindow("Speaker Interface", 800, 600)

    def _on_stt_result(self, text: str):
        self.speaker_text = text
        self.speaker_history.appendleft(text)

    def _rect(self, img, pt1, pt2, color, alpha=0.75, radius=8):
        overlay = img.copy()
        x1, y1 = pt1; x2, y2 = pt2
        cv2.rectangle(overlay, (x1+radius, y1), (x2-radius, y2), color, -1)
        cv2.rectangle(overlay, (x1, y1+radius), (x2, y2-radius), color, -1)
        for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius), (x1+radius, y2-radius), (x2-radius, y2-radius)]:
            cv2.circle(overlay, (cx, cy), radius, color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    def _put_text_wrapped(self, frame, text, x, y, max_w, font_scale=0.6, color=(240, 240, 240), thickness=1):
        words = text.split()
        line, lines = "", []
        for w in words:
            test = (line + " " + w).strip()
            (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if tw <= max_w: line = test
            else:
                if line: lines.append(line)
                line = w
        if line: lines.append(line)
        lh = int(font_scale * 35)
        for i, ln in enumerate(lines):
            cv2.putText(frame, ln, (x, y + i * lh), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

    def _draw_deaf_ui(self, frame, current_gesture, is_stable):
        h, w = frame.shape[:2]
        mode = self.modes[self.current_mode_idx]
        g_key, g_text, g_desc, g_conf = current_gesture

        # TOP LEFT: Gesture Result & Mode 
        self._rect(frame, (10, 10), (450, 160), self.COLORS["panel_bg"], alpha=0.85)
        cv2.putText(frame, f"MODE: {mode.upper()}", (30, 45), cv2.FONT_HERSHEY_DUPLEX, 0.8, self.COLORS["accent"], 2)
        
        status_col = self.COLORS["success"] if is_stable else self.COLORS["danger"]
        cv2.circle(frame, (420, 38), 10, status_col, -1)
        
        if g_key != "?":
            cv2.putText(frame, g_text, (30, 110), cv2.FONT_HERSHEY_DUPLEX, 2.0, self.COLORS["text_white"], 3)
            cv2.putText(frame, g_desc, (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS["text_gray"], 2)

        # TOP RIGHT: Incoming messages from Speaker 
        self._rect(frame, (w - 500, 10), (w - 10, 220), (40, 30, 40), alpha=0.85)
        cv2.putText(frame, "SPEAKER SAYS:", (w - 480, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS["accent2"], 2)
        
        y_spk = 90
        for i, txt in enumerate(list(self.speaker_history)[:3]):
            col = self.COLORS["text_white"] if i == 0 else self.COLORS["text_gray"]
            self._put_text_wrapped(frame, txt, w - 480, y_spk, 460, 0.85, col, 2)
            y_spk += 40

        # BOTTOM: Sentence Builder 
        self._rect(frame, (0, h - 180), (w, h), self.COLORS["panel_bg"], alpha=0.9)
        cv2.putText(frame, "MY SENTENCE:", (20, h - 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS["text_gray"], 2)
        sentence_str = " ".join(self.deaf_sentence)
        self._put_text_wrapped(frame, sentence_str or "...", 20, h - 100, w - 40, 1.2, self.COLORS["text_white"], 3)

        # HINTS 
        hints = "[X]Mode   [SPC]Add   [Bks]Del   [C]Clear   [T]Send   [P]Phrases"
        cv2.putText(frame, hints, (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, self.COLORS["text_gray"], 2)

        # Quick Phrases Overlay
        if self.show_phrases:
            px, py = w//2 - 250, h//2 - 200
            self._rect(frame, (px, py), (px+500, py+400), (30,30,40), 0.95)
            cv2.putText(frame, "QUICK PHRASES [0-9]", (px+30, py+40), cv2.FONT_HERSHEY_DUPLEX, 0.8, self.COLORS["accent"], 2)
            for i, (k, p) in enumerate(QUICK_PHRASES.items()):
                cv2.putText(frame, f"[{k}] {p}", (px+30, py+90+i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLORS["text_white"], 2)

        return frame

    def _draw_speaker_ui(self):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        frame[:] = self.COLORS["bg_dark"]
        h, w = frame.shape[:2]

        self._rect(frame, (20, 20), (w - 20, h // 2 - 10), self.COLORS["panel_bg"], alpha=1.0)
        cv2.putText(frame, "DEAF USER SAYS:", (40, 60), cv2.FONT_HERSHEY_DUPLEX, 0.8, self.COLORS["accent"], 2)
        
        display_msg = self.final_deaf_message if self.final_deaf_message else "(Waiting for message...)"
        self._put_text_wrapped(frame, display_msg, 40, 130, w - 80, 1.2, self.COLORS["text_white"], 3)

        self._rect(frame, (20, h // 2 + 10), (w - 20, h - 20), (30, 35, 40), alpha=1.0)
        
        stt_status = "MIC: LISTENING" if self.stt_active else "TYPE MODE" if self.typing_mode else "MIC: OFF"
        stt_col = self.COLORS["success"] if self.stt_active else self.COLORS["accent2"] if self.typing_mode else self.COLORS["text_gray"]
        cv2.putText(frame, stt_status, (40, h // 2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, stt_col, 2)

        amp = self.stt.amplitude if self.stt_active else 0.0
        self.wave.draw(frame, 40, h // 2 + 70, w - 80, 60, amp, color=self.COLORS["accent"])

        cv2.putText(frame, "YOU SAID:", (40, h - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.COLORS["text_gray"], 1)
        if self.typing_mode:
            cv2.putText(frame, f"> {self.typing_buf}_", (40, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS["accent2"], 2)
        else:
            recent_spk = self.speaker_history[0] if self.speaker_history else "..."
            self._put_text_wrapped(frame, recent_spk, 40, h - 70, w - 80, 0.8, self.COLORS["text_white"], 2)

        hints = "Controls: [R] Toggle Mic   [K] Type Manually   [ENTER] Send typed text"
        cv2.putText(frame, hints, (40, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS["text_gray"], 1)

        return frame

    def _handle_key(self, key, current_gesture):
        if self.typing_mode:
            if key == 13: # ENTER
                if self.typing_buf.strip():
                    self.speaker_history.appendleft(self.typing_buf)
                self.typing_buf = ""
                self.typing_mode = False
            elif key == 8: # BACKSPACE
                self.typing_buf = self.typing_buf[:-1]
            elif key == 27: # ESC
                self.typing_buf = ""
                self.typing_mode = False
            elif 32 <= key <= 126:
                self.typing_buf += chr(key)
            return

        if key in [ord('q'), 27]: return "QUIT"

        # Deaf User Controls
        elif key == ord('x'): self.current_mode_idx = (self.current_mode_idx + 1) % len(self.modes)
        elif key == ord(' '): 
            if current_gesture[0] != "?": self.deaf_sentence.append(current_gesture[1])
        elif key == 8: 
            if self.deaf_sentence: self.deaf_sentence.pop()
        elif key == ord('c'):
            self.deaf_sentence.clear()
            self.ai_result = ""
        elif key == ord('p'):
            self.show_phrases = not self.show_phrases
        elif chr(key) in QUICK_PHRASES:
            phrase = QUICK_PHRASES[chr(key)]
            self.deaf_sentence.extend(phrase.split())
        elif key == ord('t'):
            final_text = " ".join(self.deaf_sentence)
            if final_text:
                self.final_deaf_message = final_text
                self.tts.speak(final_text)
                self.deaf_sentence.clear()
                self.ai_result = ""

        # Speaker User Controls
        elif key == ord('r'):
            if self.stt_active:
                self.stt.stop_listening()
                self.stt_active = False
            else:
                self.stt.start_listening()
                self.stt_active = True
        elif key == ord('k'):
            self.typing_mode = True
            self.typing_buf = ""

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.hands.process(rgb)
            rgb.flags.writeable = True

            current_gesture = ("?", "Put hand in frame", "", 0.0)
            is_stable = False

            if results.multi_hand_landmarks:
                mode = self.modes[self.current_mode_idx]
                
                # Bước 1: Vẽ tất cả các điểm tay (Landmarks) lên màn hình
                for hand_lm, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                    mp_drawing.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS, mp_drawing_styles.get_default_hand_landmarks_style(), mp_drawing_styles.get_default_hand_connections_style())
                
                # Bước 2: Nhận diện cử chỉ tay (Tách logic Numbers ra xử lý 2 tay)
                if mode == "Numbers":
                    current_gesture = GestureClassifier.classify_numbers_multi(results.multi_hand_landmarks, results.multi_handedness)
                else:
                    # Các chế độ khác chỉ chọn cử chỉ rõ ràng nhất để tránh xung đột
                    best_gesture = ("?", "Unknown", "Unknown gesture", 0.0)
                    for hand_lm, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                        hand_label = hand_info.classification[0].label
                        g = GestureClassifier.classify(hand_lm.landmark, mode, hand_label)
                        if g[0] != "?":
                            best_gesture = g
                            break
                    
                    if best_gesture[0] == "?":
                        # Lấy tay đầu tiên quét được làm dự phòng
                        best_gesture = GestureClassifier.classify(results.multi_hand_landmarks[0].landmark, mode, results.multi_handedness[0].classification[0].label)
                    
                    current_gesture = best_gesture

                # Bước 3: Đưa vào buffer làm mượt và thêm từ vào câu
                _, is_stable = self.smoother.update(current_gesture[0])

                if is_stable and current_gesture[0] != "?" and time.time() - self.last_added_time > 1.5:
                    word = current_gesture[1]
                    # Logic: Không ghi nhận liên tục số 0 nếu người dùng chỉ đang bỏ tay xuống nghỉ (Fists)
                    if not (mode == "Numbers" and word == "0" and (not self.deaf_sentence or self.deaf_sentence[-1] == "0")):
                        if not self.deaf_sentence or self.deaf_sentence[-1] != word:
                            self.deaf_sentence.append(word)
                            self.last_added_time = time.time()


            deaf_frame = self._draw_deaf_ui(frame.copy(), current_gesture, is_stable)
            speaker_frame = self._draw_speaker_ui()

            cv2.imshow("Deaf Interface", deaf_frame)
            cv2.imshow("Speaker Interface", speaker_frame)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                if self._handle_key(key, current_gesture) == "QUIT": break

        self.stt.stop_listening()
        self.tts.stop()
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = SignLanguageDualApp(camera_index=0, max_hands=2)
    app.run()