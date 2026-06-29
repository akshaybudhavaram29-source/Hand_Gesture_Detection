"""
agent/observation.py
--------------------
Defines the Observation data structure.
Responsibility: Encapsulates what the agent perceives at a given point in time.
Follows SRP by separating data definition from the agent logic.
"""
from dataclasses import dataclass
from agent.intent_mapper import Intent
@dataclass
class Observation:
    """
    Represents a single observation made by the agent.
    
    Attributes:
        gesture_name: The raw string name of the detected gesture (e.g. 'Peace').
        intent: The mapped high-level intent (e.g. Intent.RUN_UI_TEST).
        timestamp: The time the observation was made (epoch seconds).
    """
    gesture_name: str
    intent: Intent
    timestamp: float
