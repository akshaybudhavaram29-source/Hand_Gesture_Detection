"""
camera/webcam.py
----------------
Webcam capture module for GesturePilotAI.
Handles opening the default webcam, reading frames continuously,
running hand detection, classifying gestures, overlaying live FPS,
and releasing resources cleanly on exit.
"""
import time
import cv2
from gestures.hand_detector import HandDetector
from gestures.finger_state import get_finger_states
from gestures.gesture_classifier import GestureClassifier
from gestures.gesture_history import GestureHistory
from agent.memory import Memory
from agent.planner import Planner
from agent.tools import PlaywrightTool, JMeterTool, ReportTool, BrowserTool
from agent.intent_mapper import IntentMapper
from agent.qa_agent import QAAgent
# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CAMERA_INDEX = 0                           # 0 = default / built-in webcam
WINDOW_TITLE = "GesturePilotAI – Camera Feed"
EXIT_KEY     = ord("q")                   # Press 'q' to quit
# FPS overlay appearance
FPS_FONT       = cv2.FONT_HERSHEY_SIMPLEX
FPS_POSITION   = (16, 36)                 # top-left corner (x, y)
FPS_SCALE      = 0.9
FPS_COLOR      = (0, 230, 100)            # BGR – vivid green
FPS_THICKNESS  = 2
# ──────────────────────────────────────────────
# FPS tracker
# ──────────────────────────────────────────────
class FPSCounter:
    """Calculates instantaneous frames-per-second between calls."""
    def __init__(self) -> None:
        self._prev_time: float = 0.0
    def tick(self) -> float:
        """
        Record the current timestamp and return the FPS since last tick().
        Returns:
            FPS as a float (0.0 on the very first call).
        """
        now = time.perf_counter()
        fps = 1.0 / (now - self._prev_time) if self._prev_time else 0.0
        self._prev_time = now
        return fps
# ──────────────────────────────────────────────
# Webcam class
# ──────────────────────────────────────────────
class Webcam:
    """
    Manages the full webcam pipeline:
    1. Capture  – opens the camera and reads frames.
    2. Detect   – passes frames through HandDetector.
    3. Display  – overlays FPS and shows the annotated frame.
    4. Cleanup  – releases camera and model resources on exit.
    """
    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        max_hands: int = 2,
    ) -> None:
        """
        Initialise the webcam and hand detector.
        Args:
            camera_index: Index of the camera device to open (default 0).
            max_hands:    Maximum number of hands to detect (1 or 2).
        """
        self.camera_index   = camera_index
        self.capture: cv2.VideoCapture | None = None
        # Hand detection pipeline
        self.detector = HandDetector(max_hands=max_hands)
        # Gesture classification pipeline (shared across all hands each frame)
        self.classifier = GestureClassifier()
        self.gesture_history = GestureHistory(history_size=10, threshold=7)
        # Agent orchestration pipeline
        self.intent_mapper = IntentMapper()
        tools = [PlaywrightTool(), JMeterTool(), ReportTool(), BrowserTool()]
        self.agent = QAAgent(memory=Memory(), planner=Planner(), tools=tools)
        
        # Debounce / Cooldown state
        self.last_processed_gesture = "None"
        self.last_process_time = 0.0
        self.cooldown_seconds = 5.0
        # FPS tracker
        self.fps_counter = FPSCounter()
    # ── Open / close ──────────────────────────
    def open(self) -> bool:
        """
        Open the webcam device.
        Returns:
            True if the camera opened successfully, False otherwise.
        """
        self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            print(f"[ERROR] Could not open camera at index {self.camera_index}.")
            return False
        print(f"[INFO] Camera {self.camera_index} opened successfully.")
        return True
    def release(self) -> None:
        """Release the webcam, hand detector, and all OpenCV windows."""
        if self.capture and self.capture.isOpened():
            self.capture.release()
            print("[INFO] Camera released.")
        self.detector.close()
        cv2.destroyAllWindows()
    # ── Frame reading ─────────────────────────
    def read_frame(self):
        """
        Read a single raw frame from the webcam.
        Returns:
            The captured frame (numpy ndarray), or None if reading failed.
        """
        if self.capture is None or not self.capture.isOpened():
            print("[ERROR] Camera is not open. Call open() first.")
            return None
        success, frame = self.capture.read()
        if not success:
            print("[WARNING] Failed to read frame from camera.")
            return None
        return frame
    # ── Annotation helpers ────────────────────
    def _draw_overlay_panel(self, frame, fps: float, num_hands: int, gesture: str) -> None:
        """
        Draw a semi-transparent information panel in the top-left corner.
        
        Args:
            frame:     BGR frame to annotate (modified in-place).
            fps:       Current frames-per-second value.
            num_hands: Number of detected hands.
            gesture:   Name of the primary detected gesture.
        """
        x, y = 15, 15
        w, h = 220, 110
        
        # Ensure we don't go out of bounds
        if y + h > frame.shape[0] or x + w > frame.shape[1]:
            return
        # Semi-transparent background
        overlay = frame[y:y+h, x:x+w].copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame[y:y+h, x:x+w], 0.3, 0, frame[y:y+h, x:x+w])
        # Text lines
        lines = [
            f"FPS: {fps:.1f}",
            f"Hands: {num_hands}",
            f"Gesture: {gesture}"
        ]
        
        text_y = y + 30
        for line in lines:
            cv2.putText(
                frame, line,
                (x + 15, text_y),
                FPS_FONT, 0.65,
                (255, 255, 255), 2, # White text
                cv2.LINE_AA,
            )
            text_y += 32
    def _draw_hand_annotations(self, frame, hands_data: list) -> list[str]:
        """
        For each detected hand, draw a text label above the wrist with
        handedness and confidence. Evaluates and returns the gesture for each hand.
        Args:
            frame:      BGR frame to annotate (modified in-place).
            hands_data: List of hand dicts returned by HandDetector.detect().
            
        Returns:
            List of classified gesture strings for each detected hand.
        """
        h, w, _ = frame.shape
        gestures = []
        for hand in hands_data:
            # ── Anchor point: wrist landmark (index 0) ──
            wx, wy, _ = hand["landmarks"][0]
            px = int(wx * w)
            py = int(wy * h) - 20   # start above the wrist dot
            # ── Handedness + confidence ─────────
            handedness_label = f"{hand['label']}  {hand['score']:.2f}"
            cv2.putText(
                frame, handedness_label,
                (px, py),
                FPS_FONT, 0.6,
                (0, 230, 230), 2,       # cyan
                cv2.LINE_AA,
            )
            # ── Classify gesture ───────────────
            finger_states = get_finger_states(
                hand["landmarks"], hand_label=hand["label"]
            )
            gesture = self.classifier.classify(finger_states)
            gestures.append(gesture)
            
        return gestures
    # ── Display loop ──────────────────────────
    def run(self) -> None:
        """
        Start the live camera feed loop with hand detection.
        Each iteration:
        1. Reads a raw frame from the webcam.
        2. Runs MediaPipe hand detection → draws landmarks + connections.
        3. Draws 'Left' / 'Right' labels above each wrist.
        4. Overlays the live FPS counter.
        5. Displays the annotated frame.
        6. Exits cleanly when 'q' is pressed.
        """
        if not self.open():
            return
        print(f"[INFO] Displaying feed. Press '{chr(EXIT_KEY)}' to quit.")
        try:
            while True:
                # ── 1. Capture ──────────────────────────
                frame = self.read_frame()
                if frame is None:
                    break
                # Mirror the frame for a natural selfie-camera feel
                frame = cv2.flip(frame, 1)
                # ── 2. Hand detection ───────────────────
                frame, hands_data = self.detector.detect(frame)
                # ── 3. Hand labels + gesture classification ─
                gestures = []
                if hands_data:
                    gestures = self._draw_hand_annotations(frame, hands_data)
                # ── 4. Overlay panel ──────────────────────
                fps = self.fps_counter.tick()
                raw_gesture = gestures[0] if gestures else "None"
                stable_gesture = self.gesture_history.update(raw_gesture)
                self._draw_overlay_panel(frame, fps, len(hands_data), stable_gesture)
                # ── 5. Agent Triggering (with cooldown) ────
                current_time = time.time()
                time_since_last = current_time - self.last_process_time
                
                # We only process if it's a valid gesture (not None/Unknown) and meets cooldown rules
                gesture_changed = (stable_gesture != self.last_processed_gesture)
                cooldown_expired = (time_since_last >= self.cooldown_seconds)

                if gesture_changed :
                    if stable_gesture not in ("None", "Unknown"):
                        intent = self.intent_mapper.map_gesture(stable_gesture)
                        
                        print(f"\nDetected Gesture: {stable_gesture}")
                        print(f"Mapped Intent: {intent.name}")
                        
                        self.agent.process_intent(intent, stable_gesture)
                        
                    self.last_processed_gesture = stable_gesture
                    self.last_process_time = current_time
                # ── 6. Display ──────────────────────────
                cv2.imshow(WINDOW_TITLE, frame)
                # ── 6. Exit on 'q' ──────────────────────
                if cv2.waitKey(1) & 0xFF == EXIT_KEY:
                    print("[INFO] Exit key pressed. Stopping feed.")
                    break
        finally:
            # Always release resources, even if an exception occurs
            self.release()
# ──────────────────────────────────────────────
# Entry point (run this file directly to test)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    webcam = Webcam(max_hands=2)
    webcam.run()
