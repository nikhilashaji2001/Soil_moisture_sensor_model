"""Run every comparison and save the numbers and the figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from soil import load_data, mean_error, predict_all, remove_brightness, splits

HERE = Path(__file__).parent
PREPARE = {"raw": lambda x: x, "shape only": remove_brightness}


def noise(level):
    """Random noise, as a share of each value. Fixed seed, so runs repeat."""
    return lambda x: x * (1 + np.random.default_rng(0).normal(0, level, x.shape))


FAULTS = {
    "none": None,
    "20 % darker": lambda x: x * 0.8,
    "20 % brighter": lambda x: x * 1.2,
    "1 % noise": noise(0.01),
    "3 % noise": noise(0.03),
}


def main():
    spectra, moisture, days = load_data()
    results = {"rows": len(moisture), "days": len(set(days)), "validation": {},
               "faults": {}, "per_day": {}}

    # 1. How much does the way of testing change the result?
    for model in ("average", "ridge", "forest"):
        for prep, prepare in PREPARE.items():
            for kind in ("random", "new day"):
                p = predict_all(model, prepare, spectra, moisture, splits(kind, spectra, days))
                results["validation"][f"{model} | {prep} | {kind}"] = round(mean_error(moisture, p), 2)
                if (model, prep, kind) == ("ridge", "shape only", "new day"):
                    for day in np.unique(days):
                        own = days == day
                        results["per_day"][day] = round(mean_error(moisture[own], p[own]), 2)

    # 2. What happens when the sensor signal changes after training?
    parts = splits("new day", spectra, days)
    for model in ("ridge", "forest"):
        for prep, prepare in PREPARE.items():
            for fault, change in FAULTS.items():
                p = predict_all(model, prepare, spectra, moisture, parts, change)
                results["faults"][f"{model} | {prep} | {fault}"] = round(mean_error(moisture, p), 2)

    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for part in ("validation", "per_day", "faults"):
        print(f"\n{part}: mean error in percentage points")
        for name, value in results[part].items():
            print(f"  {name:36} {value:6.2f}")
    draw(results["validation"])


def draw(values):
    rows = [("average | raw", "Always the average"), ("ridge | raw", "Ridge, raw"),
            ("ridge | shape only", "Ridge, shape only"), ("forest | raw", "Forest, raw"),
            ("forest | shape only", "Forest, shape only")]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    y = np.arange(len(rows))
    for shift, kind, label, color in ((-0.19, "random", "Random split", "#2a78d6"),
                                      (0.19, "new day", "Tested on an unseen day", "#eb6834")):
        numbers = [values[f"{key} | {kind}"] for key, _ in rows]
        ax.barh(y + shift, numbers, height=0.34, color=color, label=label)
        for pos, number in zip(y + shift, numbers):
            ax.text(number + 0.05, pos, f"{number:.2f}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(y, [text for _, text in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 4.6)
    ax.set_xlabel("Mean error (percentage points of soil moisture, lower is better)", color="#52514e")
    ax.set_title("A random split makes the models look better than they are", loc="left", fontsize=12, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=9)
    ax.tick_params(length=0, colors="#52514e")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    fig.tight_layout()
    fig.savefig(HERE / "docs" / "results.png", dpi=160)


if __name__ == "__main__":
    main()
