"""Track and enforce the run budget (number of training runs).

Only successful, non-cached trainings use budget. Invalid requests, training
errors and cache hits are free, so a confused agent is not punished twice.
"""
from dataclasses import dataclass


@dataclass
class Budget:
    max_runs: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(self.max_runs - self.used, 0)

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0

    def spend(self) -> None:
        if self.exhausted:
            raise RuntimeError("budget exhausted")
        self.used += 1

    def to_dict(self) -> dict[str, int]:
        return {"max_runs": self.max_runs, "used": self.used, "remaining": self.remaining}
