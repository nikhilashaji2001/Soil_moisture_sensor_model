"""Train on four days, then predict soil moisture on the fifth."""
import numpy as np

from soil import load_data, make_model, mean_error, remove_brightness

spectra, moisture, days = load_data()
test_day = "26 May"
test = days == test_day

model = make_model("ridge").fit(remove_brightness(spectra[~test]), moisture[~test])
predicted = model.predict(remove_brightness(spectra[test]))

print(f"Trained on {(~test).sum()} measurements, testing on {test.sum()} from {test_day}")
print("measured  predicted  difference")
for i in np.linspace(0, test.sum() - 1, 6).astype(int):
    real, guess = moisture[test][i], predicted[i]
    print(f"{real:7.1f} %{guess:9.1f} %{guess - real:+10.1f}")
print(f"Mean error on this day: {mean_error(moisture[test], predicted):.2f} percentage points")
