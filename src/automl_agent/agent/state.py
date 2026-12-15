"""Conversation state kept small for a small model.

Messages sent each turn = system prompt + intro (task, profile, catalog)
+ the last few (assistant tool call, tool result) exchanges + a fresh state note
(runs left, best so far, configs tried). Older exchanges are dropped; the state
note carries what matters from them.
"""
import json
from dataclasses import dataclass, field

from automl_agent.llm.types import Message


@dataclass
class ConversationState:
    system: str
    intro: str
    window: int = 0                                  # exchanges kept verbatim (0 = none)
    exchanges: list[list[Message]] = field(default_factory=list)
    pending_feedback: str | None = None              # correction for the next turn (bad output, repeats)
    notice: str | None = None                        # plain info for the next turn (no temperature change)

    def add_exchange(self, messages: list[Message]) -> None:
        self.exchanges.append(messages)

    def build(self, state_note: str) -> list[Message]:
        msgs: list[Message] = [{"role": "system", "content": self.system}, {"role": "user", "content": self.intro}]
        for ex in (self.exchanges[-self.window:] if self.window > 0 else []):
            msgs.extend(ex)
        note = "\n".join(x for x in (self.notice, self.pending_feedback, state_note) if x)
        msgs.append({"role": "user", "content": note})
        return msgs


def config_label(model: str, params: dict) -> str:
    return f"{model} {json.dumps(params, separators=(',', ':'), sort_keys=True)}"
