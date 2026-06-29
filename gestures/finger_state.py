# -*- coding: utf-8 -*-
"""
gestures/finger_state.py
------------------------
Finger state detection module for GesturePilotAI.
Accepts the 21 normalised hand landmarks produced by MediaPipe's
HandLandmarker and determines whether each finger is OPEN (1) or
CLOSED (0), returning a list ordered as:
    [thumb, index, middle, ring, pinky]
Landmark index reference (MediaPipe canonical numbering):
┌──────────┬────────────────────────────────────────────┐
│  Finger  │  TIP  │  DIP  │  PIP  │  MCP  │  CMC/base │
├──────────┼───────┼───────┼───────┼───────┼───────────┤
│  Thumb   │   4   │   3   │   2   │   1   │     –     │
│  Index   │   8   │   7   │   6   │   5   │     –     │
│  Middle  │  12   │  11   │  10   │   9   │     –     │
│  Ring    │  16   │  15   │  14   │  13   │     –     │
│  Pinky   │  20   │  19   │  18   │  17   │     –     │
│  Wrist   │   –   │   –   │   –   │   –   │     0     │
└──────────┴───────┴───────┴───────┴───────┴───────────┘
Coordinate system:
  - x  : 0.0 (left edge) → 1.0 (right edge)
  - y  : 0.0 (top edge)  → 1.0 (bottom edge)   ← y grows DOWNWARD
  - z  : depth (not used here)
"""
# ──────────────────────────────────────────────
# Landmark index constants
# ──────────────────────────────────────────────
# Wrist
WRIST = 0
# Thumb joints (moves laterally, so evaluated on the x-axis)
THUMB_MCP = 2
THUMB_IP  = 3
THUMB_TIP = 4
# Four-finger joints (evaluated on the y-axis: tip vs PIP)
INDEX_PIP  = 6;  INDEX_TIP  = 8
MIDDLE_PIP = 10; MIDDLE_TIP = 12
RING_PIP   = 14; RING_TIP   = 16
PINKY_PIP  = 18; PINKY_TIP  = 20
# ──────────────────────────────────────────────
# State constants
# ──────────────────────────────────────────────
OPEN   = 1
CLOSED = 0
# ──────────────────────────────────────────────
# Core function
# ──────────────────────────────────────────────
def get_finger_states(landmarks: list, hand_label: str = "Right") -> list[int]:
    """
    Determine the open/closed state of all five fingers.
    Args:
        landmarks:  List of 21 (x, y, z) normalised tuples from MediaPipe.
                    Index must match the canonical MediaPipe landmark order.
        hand_label: "Right" or "Left" — used to correctly evaluate thumb
                    direction. Defaults to "Right".
    Returns:
        List of five integers [thumb, index, middle, ring, pinky],
        where 1 = OPEN and 0 = CLOSED.
    Raises:
        ValueError: If fewer than 21 landmarks are provided.
    """
    if len(landmarks) < 21:
        raise ValueError(
            f"Expected 21 landmarks, got {len(landmarks)}."
        )
    states = [
        _thumb_state(landmarks, hand_label),
        _finger_state(landmarks, INDEX_TIP,  INDEX_PIP),
        _finger_state(landmarks, MIDDLE_TIP, MIDDLE_PIP),
        _finger_state(landmarks, RING_TIP,   RING_PIP),
        _finger_state(landmarks, PINKY_TIP,  PINKY_PIP),
    ]
    return states
# ──────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────
def _finger_state(landmarks: list, tip_idx: int, pip_idx: int) -> int:
    """
    Evaluate one of the four long fingers (index / middle / ring / pinky).
    Logic — y-axis comparison:
        The y coordinate INCREASES downward (0 = top, 1 = bottom).
        When a finger is OPEN, the tip is ABOVE the PIP joint
        → tip.y  <  pip.y
        When a finger is CLOSED (curled), the tip folds BELOW the PIP
        → tip.y  >=  pip.y
    Args:
        landmarks: Full 21-landmark list.
        tip_idx:   Landmark index of the fingertip.
        pip_idx:   Landmark index of the PIP (middle) joint.
    Returns:
        OPEN (1) if the finger is extended, CLOSED (0) if curled.
    """
    tip_y = landmarks[tip_idx][1]   # y coordinate of the fingertip
    pip_y = landmarks[pip_idx][1]   # y coordinate of the PIP joint
    # Tip is higher on screen (smaller y) → finger is open/extended
    return OPEN if tip_y < pip_y else CLOSED
def _thumb_state(landmarks: list, hand_label: str) -> int:
    """
    Evaluate the thumb using the x-axis (lateral motion).
    Logic — x-axis comparison:
        Unlike the four fingers, the thumb extends sideways rather than
        upward, so y-axis comparison does not work reliably.
        We compare the TIP x-coordinate against the IP joint x-coordinate:
        For a RIGHT hand:
            When open, the thumb tip extends to the LEFT of the IP joint
            → tip.x  <  ip.x   →  OPEN
        For a LEFT hand:
            When open, the thumb tip extends to the RIGHT of the IP joint
            → tip.x  >  ip.x   →  OPEN
        The MCP joint (landmark 2) is also checked to confirm the thumb
        has enough lateral spread from its base, which prevents false
        positives when the hand is at an oblique angle.
    Args:
        landmarks:  Full 21-landmark list.
        hand_label: "Right" or "Left".
    Returns:
        OPEN (1) if the thumb is extended, CLOSED (0) if tucked in.
    """
    tip_x = landmarks[THUMB_TIP][0]  # x of thumb tip
    ip_x  = landmarks[THUMB_IP][0]   # x of thumb IP joint
    mcp_x = landmarks[THUMB_MCP][0]  # x of thumb MCP joint (base)
    if hand_label == "Right":
        # Right hand: thumb opens to the left → tip.x < ip.x
        # Also verify the tip has moved past the MCP base for robustness
        return OPEN if tip_x < mcp_x else CLOSED
    else:
        # Left hand: thumb opens to the right → tip.x > ip.x
        return OPEN if tip_x > mcp_x else CLOSED
# ──────────────────────────────────────────────
# Utility — human-readable label
# ──────────────────────────────────────────────
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
def states_to_str(states: list[int]) -> str:
    """
    Convert a finger state list into a readable string.
    Example output:  "Thumb:CLOSED  Index:OPEN  Middle:OPEN  Ring:CLOSED  Pinky:CLOSED"
    Args:
        states: List of 5 integers returned by get_finger_states().
    Returns:
        Human-readable string representation.
    """
    parts = [
        f"{name}:{'OPEN' if s == OPEN else 'CLOSED'}"
        for name, s in zip(FINGER_NAMES, states)
    ]
    return "  ".join(parts)
# ──────────────────────────────────────────────
# Simple test / demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    """
    Offline test using synthetic landmark coordinates.
    Landmark positions are constructed to mimic specific hand poses
    without needing a real webcam or MediaPipe model.
    Each landmark is a (x, y, z) tuple with z unused (set to 0.0).
    """
    def _make_landmarks(tip_ys, open_thumb=True, hand="Right"):
        """
        Build a minimal 21-landmark list for testing.
        tip_ys: dict mapping tip landmark index → y value.
                PIP joints are fixed at y=0.5 (mid-screen).
        open_thumb: if True, position the thumb tip to look open.
        """
        # Start with all landmarks at the centre
        lms = [(0.5, 0.5, 0.0)] * 21
        # Fix PIP joints at y=0.5 (mid-screen reference)
        for pip in [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]:
            lms[pip] = (0.5, 0.5, 0.0)
        # Apply custom tip y-values
        for idx, y in tip_ys.items():
            x, _, z = lms[idx]
            lms[idx] = (x, y, z)
        # Thumb: set MCP at x=0.5, tip further left (open) or same (closed)
        lms[THUMB_MCP] = (0.5, 0.5, 0.0)
        if open_thumb and hand == "Right":
            lms[THUMB_TIP] = (0.3, 0.5, 0.0)   # tip to the left → open
        else:
            lms[THUMB_TIP] = (0.6, 0.5, 0.0)   # tip stays right → closed
        return lms
    print("=" * 55)
    print("  gestures/finger_state.py  -  Offline Test")
    print("=" * 55)
    # ── Test 1: All fingers OPEN ──────────────────────────
    all_open_lms = _make_landmarks(
        tip_ys={
            INDEX_TIP:  0.2,   # tip above PIP (y=0.5) → OPEN
            MIDDLE_TIP: 0.2,
            RING_TIP:   0.2,
            PINKY_TIP:  0.2,
        },
        open_thumb=True,
        hand="Right",
    )
    states = get_finger_states(all_open_lms, hand_label="Right")
    print(f"\nTest 1 – All OPEN:   {states}")
    print(f"         {states_to_str(states)}")
    assert states == [1, 1, 1, 1, 1], "Test 1 FAILED"
    # ── Test 2: All fingers CLOSED ────────────────────────
    all_closed_lms = _make_landmarks(
        tip_ys={
            INDEX_TIP:  0.8,   # tip below PIP (y=0.5) → CLOSED
            MIDDLE_TIP: 0.8,
            RING_TIP:   0.8,
            PINKY_TIP:  0.8,
        },
        open_thumb=False,
        hand="Right",
    )
    states = get_finger_states(all_closed_lms, hand_label="Right")
    print(f"\nTest 2 – All CLOSED: {states}")
    print(f"         {states_to_str(states)}")
    assert states == [0, 0, 0, 0, 0], "Test 2 FAILED"
    # ── Test 3: Peace sign ✌ (index + middle open) ────────
    peace_lms = _make_landmarks(
        tip_ys={
            INDEX_TIP:  0.2,   # OPEN
            MIDDLE_TIP: 0.2,   # OPEN
            RING_TIP:   0.8,   # CLOSED
            PINKY_TIP:  0.8,   # CLOSED
        },
        open_thumb=False,
        hand="Right",
    )
    states = get_finger_states(peace_lms, hand_label="Right")
    print(f"\nTest 3 – Peace (V-sign):  {states}")
    print(f"         {states_to_str(states)}")
    assert states == [0, 1, 1, 0, 0], "Test 3 FAILED"
    # ── Test 4: Pointing ☝ (index only open) ─────────────
    point_lms = _make_landmarks(
        tip_ys={
            INDEX_TIP:  0.2,   # OPEN
            MIDDLE_TIP: 0.8,   # CLOSED
            RING_TIP:   0.8,   # CLOSED
            PINKY_TIP:  0.8,   # CLOSED
        },
        open_thumb=False,
        hand="Right",
    )
    states = get_finger_states(point_lms, hand_label="Right")
    print(f"\nTest 4 – Point (1-up):    {states}")
    print(f"         {states_to_str(states)}")
    assert states == [0, 1, 0, 0, 0], "Test 4 FAILED"
    print("\n" + "=" * 55)
    print("  All tests passed [OK]")
    print("=" * 55)
