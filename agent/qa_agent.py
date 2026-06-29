"""
agent/qa_agent.py
-----------------
The main orchestrator class for GesturePilotAI.
Responsibility: Coordinates memory, planning, and tool execution.
Follows the Dependency Inversion Principle (DIP): The agent takes instances
of Memory, Planner, and Tools via its constructor, meaning it doesn't hardcode
implementations and can be easily tested or extended.
"""
import time
from typing import List, Optional
from agent.intent_mapper import Intent
from agent.memory import Memory
from agent.planner import BasePlanner
from agent.tools import BaseTool
from agent.observation import Observation
from agent.action import Action
class QAAgent:
    """
    Coordinates the flow of information: Observe -> Think -> Plan -> Act.
    """
    def __init__(
        self,
        memory: Memory,
        planner: BasePlanner,
        tools: List[BaseTool]
    ) -> None:
        """
        Inject dependencies into the agent.
        """
        self.memory = memory
        self.planner = planner
        self.tools = tools
    def observe(self, intent: Intent, gesture_name: str = "Unknown") -> Observation:
        """
        Create an observation from the detected intent and store it in memory.
        """
        observation = Observation(
            gesture_name=gesture_name,
            intent=intent,
            timestamp=time.time()
        )
        self.memory.add_observation(observation)
        return observation
    def think(self) -> None:
        """
        Analyze recent history. (Placeholder for future LLM integration).
        """
        # Review self.memory.recent_history() to build context
        pass
    def plan(self, observation: Observation) -> Optional[Action]:
        """
        Ask the planner to formulate an action based on the observation.
        """
        return self.planner.plan(observation)
    def act(self, action: Action) -> None:
        """
        Execute the selected action using the appropriate tool.
        """
        # Find the requested tool
        target_tool = next((t for t in self.tools if t.name == action.tool_name), None)
        
        if not target_tool:
            print(f"[Error] Tool '{action.tool_name}' not found.")
            return
        
        # Execute the tool
        target_tool.execute(action)
        
        # Store the action in memory
        self.memory.add_action(action)
    def process_intent(self, intent: Intent, gesture_name: str = "Unknown") -> None:
        """
        Main entry point for the agent loop when a gesture is recognized.
        """
        if intent == Intent.UNKNOWN:
            return
        print(f"\n--- QAAgent ---")
        
        # 1. Observe
        observation = self.observe(intent, gesture_name)
        
        # 2. Think
        self.think()
        
        # 3. Plan
        action = self.plan(observation)
        
        # 4. Act
        if action:
            self.act(action)
        else:
            print(f"No actionable tool required for '{intent.name}'. Standing by.")
            
        print("---------------")