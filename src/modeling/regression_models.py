from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config.settings import settings


FEATURE_COLUMNS = [
    "text__topic_specificity",
    "text__knowledge_density",
    "text__technical_term_density",
    "text__opening_hook_strength",
    "text__clarity_score",
    "text__novelty_score",
    "text__public_understandability",
    "audio__speech_rate_wpm",
    "audio__pause_frequency",
    "audio__pitch_variation",
    "audio__audio_clarity",
    "audio__rhythm_score",
    "visual__visual_complexity",
    "visual__text_overlay_density",
    "visual__information_visualization_score",
    "visual__cover_attractiveness",
    "visual__visual_clarity",
    "cross_modal__text_visual_consistency",
    "cross_modal__text_audio_consistency",
    "cross_modal__cross_modal_complementarity",
    "cross_modal__cross_modal_conflict",
    "cross_modal__concept_visualization_alignment",
]


def get_models() -> dict[str, object]:
    models: dict[str, object] = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    try:
        from xgboost import XGBRegressor

        models["xgboost"] = XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            objective="reg:squarederror",
            random_state=42,
        )
    except Exception:
        pass
    return models


def _feature_importance(model: object, columns: list[str]) -> list[dict[str, float | str]]:
    regressor = model.named_steps["model"] if isinstance(model, Pipeline) else model
    if hasattr(regressor, "feature_importances_"):
        values = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        values = np.abs(regressor.coef_)
    else:
        values = np.zeros(len(columns))
    order = np.argsort(values)[::-1]
    return [{"feature": columns[index], "importance": float(values[index])} for index in order]


def train_regression_models(
    dataset: pd.DataFrame,
    target_column: str = "diffusion_index",
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    destination = Path(output_dir) if output_dir else settings.output_dir / "models"
    destination.mkdir(parents=True, exist_ok=True)
    available_features = [column for column in FEATURE_COLUMNS if column in dataset.columns]
    if not available_features:
        raise ValueError("No supported feature columns found for modeling.")
    if target_column not in dataset.columns:
        raise ValueError(f"Missing target column: {target_column}")

    X = dataset[available_features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(dataset[target_column], errors="coerce")
    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    if len(y) < 2:
        raise ValueError("At least two valid rows are required for regression modeling.")

    test_size = 0.2 if len(y) >= 10 else 0.5
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    results: list[dict[str, object]] = []

    for name, regressor in get_models().items():
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if name in {"linear_regression", "ridge"}:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", regressor))
        model = Pipeline(steps)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions, squared=False)
        importances = _feature_importance(model, available_features)
        joblib.dump(model, destination / f"{name}.joblib")
        results.append(
            {
                "model_name": name,
                "r2": float(r2_score(y_test, predictions)) if len(y_test) > 1 else 0.0,
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(rmse),
                "top_features": [item["feature"] for item in importances[:5]],
                "feature_importance": importances,
            }
        )

    result_df = pd.DataFrame(results)
    result_df.to_json(destination / "model_results.json", orient="records", force_ascii=False, indent=2)
    result_df.drop(columns=["feature_importance"]).to_csv(destination / "model_results.csv", index=False)
    return result_df
