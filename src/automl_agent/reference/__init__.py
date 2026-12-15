"""Stored reference results (default models per dataset) to compare the agent against without rerunning."""
from automl_agent.reference.store import REFERENCE_PATH, load_reference, save_reference
from automl_agent.reference.lookup import Reference

__all__ = ["REFERENCE_PATH", "Reference", "load_reference", "save_reference"]
