"""Build the fixed ColumnTransformer: impute, one-hot encode, scale.

The same preprocessing is used by every method, so only the model differs.
"""
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from automl_agent.preprocessing.column_types import split_columns


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric, categorical = split_columns(X)
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), categorical),
        ]
    )


def with_preprocessing(X: pd.DataFrame, model: BaseEstimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])
