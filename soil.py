"""Load the soil measurements, prepare them and test models on them."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "data" / "soilmoisture_dataset.csv"


def load_data():
    """Return the camera values, the measured moisture (%) and the day of each row."""
    table = pd.read_csv(DATA_FILE, index_col=0, parse_dates=["datetime"])
    bands = [name for name in table.columns if name.isdigit()]
    spectra = table[bands].to_numpy()
    moisture = table["soil_moisture"].to_numpy()
    days = table["datetime"].dt.strftime("%d %b").to_numpy()
    check_data(spectra, moisture)
    return spectra, moisture, days


def check_data(spectra, moisture):
    """Stop early if a sensor value is missing or physically impossible."""
    if not np.isfinite(spectra).all() or not np.isfinite(moisture).all():
        raise ValueError("a measurement is missing")
    if (spectra <= 0).any() or (spectra > 1).any():
        raise ValueError("reflectance must lie between 0 and 1")
    if (moisture < 0).any() or (moisture > 100).any():
        raise ValueError("soil moisture must lie between 0 and 100 %")


def remove_brightness(spectra):
    """Divide each spectrum by its own mean, so only its shape is left."""
    return spectra / spectra.mean(axis=1, keepdims=True)


def make_model(name):
    if name == "average":  # always answers with the training average
        return DummyRegressor()
    if name == "ridge":  # linear model that keeps its weights small
        return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13)))
    if name == "forest":  # average of 200 decision trees
        return RandomForestRegressor(200, random_state=0, n_jobs=-1)
    raise ValueError(f"unknown model: {name}")


def splits(kind, spectra, days):
    """'random' mixes all days. 'new day' tests on a day the model never saw."""
    if kind == "random":
        return list(KFold(5, shuffle=True, random_state=0).split(spectra))
    if kind == "new day":
        return list(LeaveOneGroupOut().split(spectra, groups=days))
    raise ValueError(f"unknown split: {kind}")


def predict_all(model_name, prepare, spectra, moisture, parts, disturb=None):
    """Predict every row while it is in the test part.

    disturb changes the test spectra only, like a sensor fault after training.
    """
    predicted = np.empty(len(moisture))
    for train, test in parts:
        model = make_model(model_name).fit(prepare(spectra[train]), moisture[train])
        seen = spectra[test] if disturb is None else disturb(spectra[test])
        predicted[test] = model.predict(prepare(seen))
    return predicted


def mean_error(measured, predicted):
    """Mean absolute error in percentage points of soil moisture."""
    return float(np.abs(measured - predicted).mean())
