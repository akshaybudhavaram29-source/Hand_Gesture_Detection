"""
agent/intent_mapper.py
----------------------
Maps recognised gestures to high-level system intents for the GesturePilotAI agent.
Follows the Single Responsibility Principle (SRP) by isolating gesture-to-intent mappings.
"""
from enum import Enum, auto
class Intent(Enum):
    """Supported system intents triggered by gestures."""
    START_TESTING = auto()
    RUN_UI_TEST = auto()
    GENERATE_REPORT = auto()
    STOP_AGENT = auto()
    UNKNOWN = auto()
class IntentMapper:
    """
    Maps named gestures to system Intents.
    """
    
    def __init__(self) -> None:
        """Initialize the mapper with the defined gesture-to-intent mappings."""
        self._mapping = {
            "Thumbs Up": Intent.START_TESTING,
            "Peace": Intent.RUN_UI_TEST,
            "Point": Intent.GENERATE_REPORT,
            "Fist": Intent.STOP_AGENT,
            "Unknown": Intent.UNKNOWN
        }
    def map_gesture(self, gesture_name: str) -> Intent:
        """
        Convert a gesture string into an Intent enum.
        
        Args:
            gesture_name: The string name of the gesture (e.g., from GestureClassifier).
            
        Returns:
            The corresponding Intent enum, or Intent.UNKNOWN if not mapped.
        """
        return self._mapping.get(gesture_name, Intent.UNKNOWN)
if __name__ == "__main__":
    mapper = IntentMapper()
    
    tests = [
        ("Thumbs Up", Intent.START_TESTING),
        ("Peace", Intent.RUN_UI_TEST),
        ("Point", Intent.GENERATE_REPORT),
        ("Fist", Intent.STOP_AGENT),
        ("Unknown", Intent.UNKNOWN),
        ("An Unregistered Gesture", Intent.UNKNOWN),
    ]
    
    print("=" * 55)
    print("  IntentMapper  -  Unit Tests")
    print("=" * 55)
    
    passed = 0
    failed = 0
    
    for gesture, expected in tests:
        result = mapper.map_gesture(gesture)
        status = "PASS" if result == expected else "FAIL"
        
        if result == expected:
            passed += 1
        else:
            failed += 1
            
        print(f"  [{status}]  {gesture:<25} -> {result.name}")
        if status == "FAIL":
            print(f"          Expected: {expected.name}")
            
    print("-" * 55)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 55)
    
    if failed:
        raise AssertionError(f"{failed} test(s) failed.")
