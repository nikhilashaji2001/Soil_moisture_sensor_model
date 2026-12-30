import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from soil import check_data, load_data, mean_error, predict_all, remove_brightness, splits


def test_data_loads():
    spectra, moisture, days = load_data()
    assert spectra.shape == (679, 125)
    assert len(moisture) == 679 and len(set(days)) == 5


def test_brightness_has_no_effect_after_preparation():
    spectra, _, _ = load_data()
    assert np.allclose(remove_brightness(spectra), remove_brightness(spectra * 0.8))


def test_new_day_split_never_shares_a_day():
    spectra, _, days = load_data()
    for train, test in splits("new day", spectra, days):
        assert not set(days[train]) & set(days[test])


def test_impossible_values_are_rejected():
    with pytest.raises(ValueError):
        check_data(np.array([[0.2, np.nan]]), np.array([30.0]))
    with pytest.raises(ValueError):
        check_data(np.array([[0.2, 1.7]]), np.array([30.0]))


def test_mean_error():
    assert mean_error(np.array([30.0, 32.0]), np.array([31.0, 29.0])) == 2.0


def test_ridge_beats_the_average_on_unseen_days():
    spectra, moisture, days = load_data()
    parts = splits("new day", spectra, days)
    ridge = predict_all("ridge", remove_brightness, spectra, moisture, parts)
    average = predict_all("average", remove_brightness, spectra, moisture, parts)
    assert mean_error(moisture, ridge) < mean_error(moisture, average)
