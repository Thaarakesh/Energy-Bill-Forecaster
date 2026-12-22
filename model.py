"""Train the Energy Bill Forecaster model."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURES = [
    "month",
    "avg_temp_c",
    "household_size",
    "ac_hours_per_day",
    "fan_hours_per_day",
    "appliance_count",
    "previous_units",
]
TARGET = "units_consumed"


def train_model(data_path="dataset/energy_data.csv"):
    """Load data, train the model, print metrics, and return the pipeline."""
    df = pd.read_csv(data_path).drop_duplicates()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(n_estimators=200, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
    print("R2 Score:", r2_score(y_test, predictions))

    return model


if __name__ == "__main__":
    trained_model = train_model()
    joblib.dump(trained_model, "energy_model.pkl")
    print("Model saved successfully!")
