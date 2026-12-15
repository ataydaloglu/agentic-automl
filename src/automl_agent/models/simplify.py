"""How to make each model simpler (less overfitting), in words the agent can act on.

Names refer to params in search_space.py; directions only, the agent picks the values.
"""

SIMPLIFY: dict[str, str] = {
    "logistic_regression": "raise alpha",
    "ridge": "raise alpha",
    "knn": "raise n_neighbors, use weights uniform",
    "svm": "lower C, lower gamma",
    "random_forest": "lower max_depth, raise min_samples_leaf",
    "extra_trees": "lower max_depth, raise min_samples_leaf",
    "hist_gradient_boosting": "lower max_leaf_nodes, raise l2_regularization, lower max_iter",
    "xgboost": "lower max_depth, subsample 0.8, lower n_estimators",
}


def simplify_hint(model: str) -> str:
    return SIMPLIFY.get(model, "use fewer / smaller params")
