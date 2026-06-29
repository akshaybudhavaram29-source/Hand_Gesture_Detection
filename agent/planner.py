"""
agent/planner.py
----------------
Translates high-level intents into actionable plans for the agent.
Responsibility: Decides WHICH action to perform based on the user intent.
Follows the Dependency Inversion Principle (DIP): Defines an interface that can
be swapped out for more complex AI-driven planners later.
"""
from abc import ABC, abstractmethod
from typing import Optional
from agent.intent_mapper import Intent
from agent.action import Action
from agent.observation import Observation
class BasePlanner(ABC):
    """Abstract interface for agent planning logic."""
    @abstractmethod
    def plan(self, observation: Observation) -> Optional[Action]:
        """
        Determine the next best action to execute based on the observation.
        """
        pass
class Planner(BasePlanner):
    """
    A naive planner that maps simple intents directly to static Actions.
    """
    def plan(self, observation: Observation) -> Optional[Action]:
        """
        Match the intent to a predefined Action.
        """
        intent = observation.intent
        
        # Inject context into parameters for tools to use
        params = {
            "gesture_name": observation.gesture_name,
            "intent_name": intent.name,
            "timestamp": observation.timestamp
        }
        
        if intent == Intent.START_TESTING:
            return Action(action_name="Start Load Test", tool_name="JMeterTool", parameters=params)
        elif intent == Intent.RUN_UI_TEST:
            return Action(action_name="Run UI Test", tool_name="PlaywrightTool", parameters=params)
        elif intent == Intent.GENERATE_REPORT:
            return Action(action_name="Generate Report", tool_name="ReportTool", parameters=params)
        else:
            # Intents like STOP_AGENT or UNKNOWN return no actionable plan
            return None