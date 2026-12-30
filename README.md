# Soil moisture from sensor data

Can a camera tell how wet the soil is, and does the model still work on a day it
has never seen? This small Python project answers both with real field
measurements. The idea behind it: farm machines meet new weather and light every
day, so a model that only works on known days is of little use.

![Mean error of each model with both ways of testing](docs/results.png)

## Data

679 measurements over five days in May 2017 in Karlsruhe, Germany.

- **Input:** 125 reflectance values between 450 and 950 nm from a hyperspectral camera
- **Target:** soil moisture in percent from a probe 2 cm deep

The data was recorded by Felix M. Riese and Sina Keller at the Karlsruhe Institute
of Technology (KIT), not by me. It is published under CC BY 4.0:
[doi.org/10.5281/zenodo.1227837](https://doi.org/10.5281/zenodo.1227837).
The CSV file is unchanged.

## Method

1. Check the data for missing or impossible values.
2. Use the spectra as they are ("raw"), or divide each by its own mean so that
   only its shape is left ("shape only").
3. Train ridge regression and a random forest. Always answering with the training
   average is the baseline.
4. Test in two ways: on a random fifth of the data, and on a whole day that was
   left out of training.
5. Change the test signal, as a dirty or noisy sensor would, and measure again.

## Results

Mean error in percentage points of soil moisture. Lower is better.

| Model | Random split | Unseen day |
|---|---|---|
| Always the average | 3.01 | 3.84 |
| Ridge, raw | 0.94 | 1.98 |
| **Ridge, shape only** | 0.96 | **1.87** |
| Forest, raw | 0.41 | 2.14 |
| Forest, shape only | 0.69 | 3.94 |

- **The way of testing matters most.** The raw forest looks best on a random split
  (0.41). On an unseen day its error is five times larger, and ridge is ahead.
  Measurements are two minutes apart, so a random split puts near copies of the
  test data into training.
- **Brightness:** with "shape only", a signal that is 20 % darker or brighter
  changes nothing, because the preparation divides brightness out. The raw ridge
  error rises from 1.98 to as much as 2.49.
- **Noise is the weak point:** with 3 % random noise the shape-only ridge error
  rises from 1.87 to 5.00, which is worse than the baseline. The raw forest stays
  at 2.12.

## Limits

- One soil sample and five days. Other soils are not tested, and the difference
  between the two ridge versions is too small to call a winner.
- The errors per day range from 1.05 to 3.60.
- The brightness and noise faults are simulated.
- Nothing here has run on a machine or in real time.

## Run it

```
pip install -r requirements.txt
python demo.py          # a few seconds: train on four days, predict the fifth
python run_study.py     # about a minute: all numbers and the figure
python -m pytest        # the tests
```

`soil.py` holds the data checks, the models and the test methods.

Built in December 2026 with the help of an AI assistant.
