"""
gestures/hand_detector.py
--------------------------
Hand detection module for GesturePilotAI.
Uses the MediaPipe Tasks HandLandmarker API (mediapipe >= 0.10.x)
to detect up to two hands per frame, draw all 21 landmarks and
their connections, and expose raw landmark data for downstream
gesture recognition.
"""
import cv2
import mediapipe as mp
import numpy as np
# ──────────────────────────────────────────────
# MediaPipe Tasks API aliases
# ──────────────────────────────────────────────
_vision        = mp.tasks.vision
_HandLandmarker        = _vision.HandLandmarker
_HandLandmarkerOptions = _vision.HandLandmarkerOptions
_HandLandmarksConnections = _vision.HandLandmarksConnections
_RunningMode           = _vision.RunningMode
_BaseOptions           = mp.tasks.BaseOptions
_drawing_utils         = _vision.drawing_utils
_drawing_styles        = _vision.drawing_styles
# ──────────────────────────────────────────────
# Drawing colours (BGR)
# ──────────────────────────────────────────────
_LANDMARK_COLOR    = (0, 230, 230)   # cyan dots
_CONNECTION_COLOR  = (255, 255, 255) # white lines
_LANDMARK_RADIUS   = 5
_CONNECTION_THICK  = 2
# ──────────────────────────────────────────────
# HandDetector class
# ──────────────────────────────────────────────
class HandDetector:
    """
    Detects hands in a BGR frame using the MediaPipe Tasks HandLandmarker.
    Responsibilities:
    - Load the .task model file and initialise the landmarker.
    - Run synchronous (LIVE_STREAM-style) inference on each frame.
    - Draw 21 landmarks and their connections onto the frame.
    - Expose per-hand landmark lists for gesture logic.
    """
    def __init__(
        self,
        model_path: str = "assets/hand_landmarker.task",
        max_hands: int = 2,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        presence_confidence: float = 0.5,
    ) -> None:
        """
        Initialise the HandLandmarker in VIDEO running mode.
        Args:
            model_path:             Path to the hand_landmarker.task model file.
            max_hands:              Maximum number of hands to detect (1 or 2).
            detection_confidence:   Min score to consider a detection valid.
            tracking_confidence:    Min score to keep tracking across frames.
            presence_confidence:    Min score to consider a hand present.
        """
        self.max_hands = max_hands
        self._frame_timestamp_ms = 0  # monotonic counter for VIDEO mode
        # Build the landmarker options
        options = _HandLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=model_path),
            running_mode=_RunningMode.VIDEO,       # synchronous, frame-by-frame
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        # Create the landmarker context manager instance
        self._landmarker = _HandLandmarker.create_from_options(options)
        print(
            f"[INFO] HandDetector ready "
            f"(max_hands={max_hands}, model='{model_path}')"
        )
    # ── Core detection ────────────────────────
    def detect(self, frame):
        """
        Run hand detection on a single BGR frame.
        MediaPipe expects an mp.Image in RGB format; conversion is handled
        internally. Landmarks and connections are drawn onto the frame.
        Args:
            frame: A BGR image (numpy ndarray) from OpenCV.
        Returns:
            tuple:
                - frame      : Annotated BGR frame with landmarks drawn.
                - hands_data : List of per-hand dicts, or [] if no hands found.
            Each dict contains:
                - "landmarks" : List of 21 (x, y, z) normalised tuples.
                - "label"     : "Left" or "Right".
                - "score"     : Handedness confidence (float 0–1).
        """
        # ── 1. Convert BGR → RGB and wrap in mp.Image ──
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        # ── 2. Run inference (VIDEO mode requires a monotonic timestamp) ──
        self._frame_timestamp_ms += 33          # ~30 fps equivalent
        result = self._landmarker.detect_for_video(
            mp_image, self._frame_timestamp_ms
        )
        # ── 3. Draw landmarks and parse data ──
        hands_data = []
        if result.hand_landmarks:
            h, w, _ = frame.shape
            for idx, hand_landmarks in enumerate(result.hand_landmarks):
                # -- Draw connections (lines between landmarks) --
                self._draw_connections(frame, hand_landmarks, w, h)
                # -- Draw landmark dots on top of connections --
                self._draw_landmark_dots(frame, hand_landmarks, w, h)
                # -- Collect structured data for gesture logic --
                label = "Unknown"
                score = 0.0
                if result.handedness and idx < len(result.handedness):
                    cat   = result.handedness[idx][0]
                    label = cat.category_name  # "Left" or "Right"
                    score = cat.score
                hands_data.append({
                    "landmarks": [(lm.x, lm.y, lm.z) for lm in hand_landmarks],
                    "label":     label,
                    "score":     score,
                })
        return frame, hands_data
    # ── Private drawing helpers ───────────────
    def _draw_connections(self, frame, landmarks, w: int, h: int) -> None:
        """
        Draw white lines along all standard MediaPipe hand connections.
        Args:
            frame:     BGR frame to draw onto (modified in-place).
            landmarks: List of 21 NormalizedLandmark objects.
            w, h:      Frame width and height in pixels.
        """
        # HAND_CONNECTIONS is a frozenset of (start_idx, end_idx) pairs
        for connection in _HandLandmarksConnections.HAND_CONNECTIONS:
            start_idx = connection.start
            end_idx   = connection.end
            start_lm = landmarks[start_idx]
            end_lm   = landmarks[end_idx]
            # Convert normalised [0,1] coordinates → pixel coordinates
            x0, y0 = int(start_lm.x * w), int(start_lm.y * h)
            x1, y1 = int(end_lm.x   * w), int(end_lm.y   * h)
            cv2.line(frame, (x0, y0), (x1, y1), _CONNECTION_COLOR, _CONNECTION_THICK)
    def _draw_landmark_dots(self, frame, landmarks, w: int, h: int) -> None:
        """
        Draw a filled cyan circle at each of the 21 landmark positions.
        Args:
            frame:     BGR frame to draw onto (modified in-place).
            landmarks: List of 21 NormalizedLandmark objects.
            w, h:      Frame width and height in pixels.
        """
        for lm in landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            cv2.circle(frame, (px, py), _LANDMARK_RADIUS, _LANDMARK_COLOR, cv2.FILLED)
    # ── Resource cleanup ──────────────────────
    def close(self) -> None:
        """Release the HandLandmarker model resources."""
        self._landmarker.close()
        print("[INFO] HandDetector closed.")