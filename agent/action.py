"""
agent/action.py
---------------
Defines the Action data structure.
Responsibility: Encapsulates the details of an operation the agent intends to perform.
Follows SRP by providing a standard contract between the Planner and the Tools.
"""
from dataclasses import dataclass, field
from typing import Dict, Any
@dataclass
class Action:
    """
    Represents an action chosen by the planner to be executed by a tool.
    
    Attributes:
        action_name: A human-readable description of the intended action.
        tool_name: The target tool designated to execute this action.
        parameters: A dictionary of arguments/data required by the tool.
    """
    action_name: str
    tool_name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
