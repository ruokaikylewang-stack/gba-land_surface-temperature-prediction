"""Classical (scikit-learn / XGBoost) model constructors from config params."""
from __future__ import annotations

from typing import Any


def build_linear_regression(params: dict[str, Any]):
    from sklearn.linear_model import LinearRegression

    return LinearRegression(**params)


def build_random_forest(params: dict[str, Any]):
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**params)


def build_xgboost(params: dict[str, Any]):
    import xgboost as xgb

    return xgb.XGBRegressor(**params)
