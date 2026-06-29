"""
gestures/gesture_history.py
---------------------------
Gesture stabilization module for GesturePilotAI.
Provides a GestureHistory class that maintains a rolling window of recent
gestures and applies a threshold filter to determine the "stable" gesture,
preventing flickering and ignoring short-lived misclassifications.
"""
from collections import deque, Counter
class GestureHistory:
    """
    Tracks a history of detected gestures and determines the stable gesture
    based on a minimum threshold of occurrences within the history window.
    """
    def __init__(self, history_size: int = 10, threshold: int = 7) -> None:
        """
        Initialise the gesture history tracker.
        Args:
            history_size: Number of recent gestures to keep in memory.
            threshold:    Minimum occurrences required to consider a gesture stable.
        """
        self.history_size = history_size
        self.threshold = threshold
        self.history = deque(maxlen=history_size)
        self.stable_gesture = "None"
    def update(self, new_gesture: str) -> str:
        """
        Add a new gesture observation and recalculate the stable gesture.
        Args:
            new_gesture: The gesture detected in the current frame.
        Returns:
            The current stable gesture (string).
        """
        # If no gesture was detected (e.g., hand lost), we could record "None"
        # to ensure the history eventually clears out old gestures.
        if not new_gesture:
            new_gesture = "None"
            
        self.history.append(new_gesture)
        # Only evaluate stability if we have enough history,
        # otherwise we just keep returning the initial stable_gesture ("None")
        if len(self.history) == self.history_size:
            # Count frequencies of gestures in the current window
            counts = Counter(self.history)
            most_common_gesture, count = counts.most_common(1)[0]
            # If the most frequent gesture meets our threshold, it becomes the new stable state
            if count >= self.threshold:
                self.stable_gesture = most_common_gesture
        return self.stable_gesture
    def clear(self) -> None:
        """Clear the history and reset the stable gesture."""
        self.history.clear()
        self.stable_gesture = "None"
# ──────────────────────────────────────────────
# Unit-test style examples
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  GestureHistory  -  Unit Tests")
    print("=" * 55)
    history = GestureHistory(history_size=10, threshold=7)
    
    # Test 1: Fill with Open Palm, should stabilize to Open Palm
    for _ in range(7):
        stable = history.update("Open Palm")
    
    print(f"  [TEST] After 7 'Open Palm's (history not full): '{stable}'")
    
    for _ in range(3):
        stable = history.update("Open Palm")
    print(f"  [TEST] After 10 'Open Palm's (history full):    '{stable}'")
    assert stable == "Open Palm"
    
    # Test 2: Blip of a wrong gesture, should ignore
    history.update("Fist")
    history.update("Fist")
    stable = history.update("Open Palm")
    print(f"  [TEST] After 2 'Fist' blips:                    '{stable}'")
    assert stable == "Open Palm"
    
    # Test 3: sustained change to Fist, should update
    for _ in range(7):
        stable = history.update("Fist")
    print(f"  [TEST] After 7 sustained 'Fist's:               '{stable}'")
    assert stable == "Fist"
    print("=" * 55)
    print("  All tests passed [OK]")
    print("=" * 55)
