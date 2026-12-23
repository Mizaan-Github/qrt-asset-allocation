![Illustration: decision trees growing from the centre](assets/banner.jpg)

# Asset allocation performance forecasting

**QRT × ENS Data Challenge 2026. Final rank: 125th out of 2,060 participants (top 6%).**

For each asset allocation and each anonymised date, the task is to predict whether the next return is positive or negative. The score is the accuracy.

## Two very different parts

**1. A forecasting model.** LightGBM on features built from the last 20 returns and volumes, validated with groups that follow the time order. Out-of-fold accuracy: 0.527, against 0.508 for the public benchmark. This is what the model can really forecast.

**2. A reconstruction of the test set.** The final submission (v44, public score 0.7788) is not a forecast:

* The dates are shuffled, but the 20-day windows overlap. The order of the test dates can be rebuilt.
* For about 58% of the rows, the target day appears in the window of a later test row, so its sign is read there.
* For most of the other rows, the sign is estimated from public prices of the target day itself.

The jump from 0.53 to 0.78 comes from this second part. It could not be used in real trading.

## Files

| Path | Content |
|---|---|
| `earlier-versions/legacy/` | Forecasting model and first matching of the windows |
| `earlier-versions/` | Versions 16 to 39 |
| `v44/` | Partial rewrite of the final version (December 2026). The original code was lost |

The challenge data is not included. The scripts expect it in `data/`, and some paths need to be adapted before running. The comments are partly in French.
