"""Read-only access to the reference results for comparisons.

Example:
    ref = load_reference()
    ref.best("phoneme")            # -> ("random_forest", 0.8928)
    ref.score("phoneme", "knn")    # primary metric, validation mean
    ref.gap_to_best("phoneme", 0.90)
    ref.best("phoneme", split="test")   # best default model on the held-out test split

split="val" is the CV mean on the training split (best/worst stored in the file);
split="test" is the single held-out test score (best/worst computed here).
"""


class Reference:
    def __init__(self, data: dict):
        self.data = data

    @property
    def setup(self) -> dict:
        return self.data["setup"]

    def datasets(self) -> list[str]:
        return list(self.data["datasets"])

    def dataset(self, name: str) -> dict:
        return self.data["datasets"][name]

    def models(self, name: str) -> list[str]:
        return list(self.dataset(name)["models"])

    def primary_metric(self, name: str) -> str:
        return self.dataset(name)["primary_metric"]

    def score(self, name: str, model: str, metric: str | None = None, split: str = "val") -> float:
        metric = metric or self.primary_metric(name)
        value = self.dataset(name)["models"][model][split][metric]
        return value["mean"] if isinstance(value, dict) else value

    def std(self, name: str, model: str, metric: str | None = None) -> float:
        metric = metric or self.primary_metric(name)
        return self.dataset(name)["models"][model]["val"][metric]["std"]

    def best(self, name: str, split: str = "val") -> tuple[str, float]:
        m = self.dataset(name)["best_model"] if split == "val" else \
            max(self.models(name), key=lambda x: self.score(name, x, split=split))
        return m, self.score(name, m, split=split)

    def worst(self, name: str, split: str = "val") -> tuple[str, float]:
        m = self.dataset(name)["worst_model"] if split == "val" else \
            min(self.models(name), key=lambda x: self.score(name, x, split=split))
        return m, self.score(name, m, split=split)

    def gap_to_best(self, name: str, value: float) -> float:
        """Positive means `value` beats the best default model (primary metric, higher is better)."""
        return value - self.best(name)[1]
