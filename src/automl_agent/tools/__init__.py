"""Tools the LLM can call. Inputs are strict JSON; errors are returned as feedback, never raised.

The agent only ever sees anonymous data: no dataset name, original column names or class labels.
"""
from automl_agent.tools.context import ToolContext, make_context
from automl_agent.tools.registry import TOOLS, call_tool, dispatch, schemas_for

__all__ = ["TOOLS", "ToolContext", "call_tool", "dispatch", "make_context", "schemas_for"]
