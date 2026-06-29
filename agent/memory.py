"""
agent/memory.py
---------------
Handles context and state for the agent.
Responsibility: Stores and retrieves recent observations and executed actions.
Follows the Single Responsibility Principle (SRP): Only deals with state management.
"""
from collections import deque
from typing import List
from agent.observation import Observation
from agent.action import Action
class Memory:
    """
    In-memory storage for the agent's recent context.
    Maintains bounded lists for observations and actions (max 20 items each).
    """
    def __init__(self, max_history: int = 20) -> None:
        """Initialize the bounded history buffers."""
        self.max_history = max_history
        self._observations = deque(maxlen=max_history)
        self._actions = deque(maxlen=max_history)
    def add_observation(self, observation: Observation) -> None:
        """Record a new observation."""
        self._observations.append(observation)
    def add_action(self, action: Action) -> None:
        """Record an executed action."""
        self._actions.append(action)
    def recent_history(self) -> dict:
        """
        Retrieve the recent context.
        
        Returns:
            A dictionary containing recent observations and actions.
        """
        return {
            "observations": list(self._observations),
            "actions": list(self._actions)
        }
    def clear(self) -> None:
        """Clear all memory."""
        self._observations.clear()
        self._actions.clear()
