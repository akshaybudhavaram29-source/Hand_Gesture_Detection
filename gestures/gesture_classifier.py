"""
gestures/gesture_classifier.py
-------------------------------
Gesture classification module for GesturePilotAI.
Accepts the 5-element finger state list produced by finger_state.py
and maps it to a named gesture string.
Finger state list format:
    [thumb, index, middle, ring, pinky]
    1 = OPEN  |  0 = CLOSED
Supported gestures:
    - Open Palm   → [1, 1, 1, 1, 1]
    - Fist        → [0, 0, 0, 0, 0]
    - Peace       → [0, 1, 1, 0, 0]
    - Point       → [0, 1, 0, 0, 0]
    - Thumbs Up   → [1, 0, 0, 0, 0]
    - Unknown     → anything else
"""
# ──────────────────────────────────────────────
# Gesture name constants
# ──────────────────────────────────────────────
GESTURE_OPEN_PALM  = "Open Palm"
GESTURE_FIST       = "Fist"
GESTURE_PEACE      = "Peace"
GESTURE_POINT      = "Point"
GESTURE_THUMBS_UP  = "Thumbs Up"
GESTURE_UNKNOWN    = "Unknown"
# ──────────────────────────────────────────────
# GestureClassifier class
# ──────────────────────────────────────────────
class GestureClassifier:
    """
    Maps a 5-element finger state list to a named gesture.
    Each gesture is defined as a fixed finger-state pattern (signature).
    The classify() method iterates the registered gestures in priority
    order and returns the name of the first match, or "Unknown".
    Adding a new gesture:
        Register it in _build_gesture_map() as:
            "Gesture Name": [thumb, index, middle, ring, pinky]
    """
    def __init__(self) -> None:
        """Initialise the classifier and build the gesture map."""
        # Ordered list of (gesture_name, required_finger_pattern) tuples.
        # Order matters only when two patterns could partially overlap.
        self._gestures: list[tuple[str, list[int]]] = self._build_gesture_map()
    # ── Gesture definitions ───────────────────
    def _build_gesture_map(self) -> list[tuple[str, list[int]]]:
        """
        Define all recognised gestures as [thumb, index, middle, ring, pinky].
        Returns:
            Ordered list of (name, pattern) tuples.
        """
        return [
            # All five fingers extended straight out
            (GESTURE_OPEN_PALM, [1, 1, 1, 1, 1]),
            # All five fingers curled into a fist
            (GESTURE_FIST,      [0, 0, 0, 0, 0]),
            # Index and middle extended, rest closed (V-sign)
            (GESTURE_PEACE,     [0, 1, 1, 0, 0]),
            # Only index finger extended (pointing)
            (GESTURE_POINT,     [0, 1, 0, 0, 0]),
            # Only thumb extended upward, four fingers closed
            (GESTURE_THUMBS_UP, [1, 0, 0, 0, 0]),
        ]
    # ── Core classification ───────────────────
    def classify(self, finger_states: list[int]) -> str:
        """
        Classify a set of finger states into a named gesture.
        Args:
            finger_states: A list of 5 integers [thumb, index, middle, ring, pinky]
                           where 1 = OPEN and 0 = CLOSED, as returned by
                           gestures.finger_state.get_finger_states().
        Returns:
            The name of the matched gesture as a string,
            or "Unknown" if no pattern matches.
        Raises:
            ValueError: If finger_states does not contain exactly 5 elements.
        """
        if len(finger_states) != 5:
            raise ValueError(
                f"finger_states must have exactly 5 elements, "
                f"got {len(finger_states)}: {finger_states}"
            )
        # Iterate patterns in registration order; return the first full match
        for gesture_name, pattern in self._gestures:
            if finger_states == pattern:
                return gesture_name
        # No pattern matched
        return GESTURE_UNKNOWN
    # ── Convenience helpers ───────────────────
    def all_gestures(self) -> list[str]:
        """
        Return the names of all registered gestures (excluding Unknown).
        Returns:
            List of gesture name strings in registration order.
        """
        return [name for name, _ in self._gestures]
    def describe(self) -> str:
        """
        Return a human-readable table of all registered gesture patterns.
        Returns:
            Multi-line string showing each gesture and its finger pattern.
        """
        header = f"{'Gesture':<14}  Thumb  Index  Middle  Ring  Pinky"
        sep    = "-" * len(header)
        rows   = [header, sep]
        for name, pattern in self._gestures:
            t, i, m, r, p = pattern
            rows.append(
                f"{name:<14}  {'OPEN' if t else 'CLOS':>5}  "
                f"{'OPEN' if i else 'CLOS':>5}  "
                f"{'OPEN' if m else 'CLOS':>6}  "
                f"{'OPEN' if r else 'CLOS':>4}  "
                f"{'OPEN' if p else 'CLOS':>5}"
            )
        return "\n".join(rows)
# ──────────────────────────────────────────────
# Unit-test style examples
# ──────────────────────────────────────────────
def _run_tests() -> None:
    """
    Validate the GestureClassifier against known finger-state patterns.
    Each test specifies:
        - A descriptive label
        - The input finger_states list
        - The expected gesture name string
    Exits with a summary of passed / failed tests.
    """
    classifier = GestureClassifier()
    # ── Test cases ────────────────────────────
    # Format: (description, finger_states, expected_gesture)
    tests: list[tuple[str, list[int], str]] = [
        # ── Exact matches ──────────────────────
        ("Open Palm",
         [1, 1, 1, 1, 1],
         GESTURE_OPEN_PALM),
        ("Fist",
         [0, 0, 0, 0, 0],
         GESTURE_FIST),
        ("Peace / V-sign",
         [0, 1, 1, 0, 0],
         GESTURE_PEACE),
        ("Point / index only",
         [0, 1, 0, 0, 0],
         GESTURE_POINT),
        ("Thumbs Up",
         [1, 0, 0, 0, 0],
         GESTURE_THUMBS_UP),
        # ── Unknown patterns ───────────────────
        ("Ring finger only (Unknown)",
         [0, 0, 0, 1, 0],
         GESTURE_UNKNOWN),
        ("Index + Pinky (Unknown)",
         [0, 1, 0, 0, 1],
         GESTURE_UNKNOWN),
        ("All except thumb (Unknown)",
         [0, 1, 1, 1, 1],
         GESTURE_UNKNOWN),
        # ── Edge cases ─────────────────────────
        ("Thumb + Index (Unknown)",
         [1, 1, 0, 0, 0],
         GESTURE_UNKNOWN),
        ("Thumb + Pinky (Unknown)",
         [1, 0, 0, 0, 1],
         GESTURE_UNKNOWN),
    ]
    # ── Run and report ────────────────────────
    print("=" * 55)
    print("  GestureClassifier  -  Unit Tests")
    print("=" * 55)
    passed = 0
    failed = 0
    for description, states, expected in tests:
        result = classifier.classify(states)
        status = "PASS" if result == expected else "FAIL"
        if result == expected:
            passed += 1
        else:
            failed += 1
        print(
            f"  [{status}]  {description:<30} "
            f"states={states}  ->  '{result}'"
        )
        if status == "FAIL":
            print(f"          Expected: '{expected}'")
    print("-" * 55)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 55)
    # ── Gesture map description ───────────────
    print()
    print(classifier.describe())
    print()
    if failed:
        raise AssertionError(f"{failed} test(s) failed.")
# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    _run_tests()
