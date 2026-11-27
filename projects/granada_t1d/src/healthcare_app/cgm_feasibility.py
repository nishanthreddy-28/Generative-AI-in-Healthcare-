"""Constructive bounded-glucose sensitivity sampling, independent of calibration.

Synthetic days contain 96 equally weighted 15-minute readings in [40, 500].
Range labels are exact: below 70, inclusive 70--180, and above 180. CV uses
sample standard deviation (ddof=1), matching the observed CGM aggregator.
This is a mathematical witness, not a physiological or temporal glucose model.
"""
import numpy as np


SAMPLING_VERSION = "bounded_96_reading_distribution_v1"
READINGS_PER_DAY = 96
LOWER = np.array([40., 70., np.nextafter(180., np.inf)])
UPPER = np.array([np.nextafter(70., -np.inf), 180., 500.])


def _array(core):
    values = np.asarray(core, dtype=float)
    if values.ndim < 1 or values.shape[-1] != 4 or not np.isfinite(values).all():
        raise ValueError("CGM states must have four finite core metrics.")
    return values


def _probabilities(core):
    return np.stack((core[..., 2], core[..., 1], 100. - core[..., 1] - core[..., 2]), axis=-1) / 100.


def _minimum_locations(probabilities, mean):
    # KKT solution to min sum p_i * x_i**2 with sum p_i*x_i=mean:
    # all free conditional means equal one multiplier, clipped by stratum.
    left = np.full(mean.shape, 40.)
    right = np.full(mean.shape, 500.)
    for _ in range(50):
        middle = (left + right) / 2
        expectation = (probabilities * np.clip(middle[..., None], LOWER, UPPER)).sum(axis=-1)
        left = np.where(expectation < mean, middle, left)
        right = np.where(expectation >= mean, middle, right)
    return np.clip(((left + right) / 2)[..., None], LOWER, UPPER)


def moment_bounds(core):
    """Exact continuous-distribution moment bounds at the requested range masses.

    The extrema use closed numerical endpoints just inside the open strata.
    Fractional range masses are allowed here; this is a necessary, not sufficient,
    check for an empirical day of 64--96 readings.
    """
    values = _array(core)
    probabilities = _probabilities(values)
    if (probabilities < -1e-12).any() or (probabilities > 1 + 1e-12).any():
        raise ValueError("CGM range percentages must be nonnegative and sum to 100.")
    probabilities = np.clip(probabilities, 0, 1)
    mean_min = (probabilities * LOWER).sum(axis=-1)
    mean_max = (probabilities * UPPER).sum(axis=-1)
    mean = np.clip(values[..., 0], mean_min, mean_max)
    locations = _minimum_locations(probabilities, mean)
    variance_min = (probabilities * (locations - mean[..., None]) ** 2).sum(axis=-1)
    # Within each stratum E[G^2] <= (a+b)*E[G] - a*b. Maximizing
    # this linear envelope allocates mean budget to descending a+b slopes.
    budget = np.maximum(mean - mean_min, 0)
    conditional_increment = np.zeros_like(probabilities)
    for group in (2, 1, 0):
        increment = np.minimum(budget, probabilities[..., group] * (UPPER[group] - LOWER[group]))
        conditional_increment[..., group] = increment
        budget = np.maximum(budget - increment, 0)
    second_max = (probabilities * LOWER ** 2 + conditional_increment * (LOWER + UPPER)).sum(axis=-1)
    variance_max = np.maximum(second_max - mean ** 2, variance_min)
    return mean_min, mean_max, variance_min, variance_max


def central_validity(core):
    """Gate unmodified central outputs with necessary bounded-moment checks.

    Observed CV used sample SD with 64--96 readings. Without a future reading
    count, accept only if *some* count in that interval could have the requested
    variance. Passing is deliberately not a claim of an empirical-day witness.
    """
    values = _array(core)
    low, high, variance_low, variance_high = moment_bounds(values)
    sample_variance = (values[..., 0] * values[..., 3] / 100.) ** 2
    mean_bad = (values[..., 0] < low - 1e-8) | (values[..., 0] > high + 1e-8)
    variance_bad = ((sample_variance * 95 / 96 < variance_low - 1e-7)
                    | (sample_variance * 63 / 64 > variance_high + 1e-7)
                    | (values[..., 3] < 0))
    return {"valid": ~(mean_bad | variance_bad), "mean_invalid": mean_bad,
            "variance_invalid": variance_bad}


def project_sensitivity(core, *, return_readings=False):
    """Build feasible 96-reading days from already marginal-bounded proposals.

    Largest-remainder rounding selects integer stratum counts. Mean is projected
    into the attainable interval. A minimum-variance witness and a bounded
    high-variance witness have that same mean; interpolating their readings
    obtains the requested sample CV when possible. Otherwise CV is projected
    to this constructive interval. The high-variance witness need not be the
    global finite-sample maximum; this is not a nearest-point projection.

    The deterministic witness's reading order carries no physiological meaning.
    """
    values = _array(core)
    shape = values.shape[:-1]
    flat = values.reshape(-1, 4)
    probabilities = _probabilities(flat)
    if (probabilities < -1e-12).any() or (probabilities > 1 + 1e-12).any() or (flat[:, 3] < 0).any():
        raise ValueError("Sensitivity proposals must have bounded range percentages and nonnegative CV.")
    probabilities = np.clip(probabilities, 0, 1)
    desired_counts = probabilities * READINGS_PER_DAY
    counts = np.floor(desired_counts).astype(int)
    missing = READINGS_PER_DAY - counts.sum(axis=-1)
    order = np.argsort(-(desired_counts - counts), axis=-1, kind="stable")
    for rank in range(3):
        rows = np.flatnonzero(missing > rank)
        counts[rows, order[rows, rank]] += 1
    probabilities = counts / READINGS_PER_DAY
    lower_mean = (probabilities * LOWER).sum(axis=-1)
    upper_mean = (probabilities * UPPER).sum(axis=-1)
    mean = np.clip(flat[:, 0], lower_mean, upper_mean)
    locations = _minimum_locations(probabilities, mean)

    # Keep equal-stratum slots together so convex interpolation preserves every
    # reading's range membership, including the strict below/above thresholds.
    slots = np.arange(READINGS_PER_DAY)[None, :]
    group = (slots >= counts[:, :1]).astype(int) + (slots >= counts[:, :2].sum(axis=-1, keepdims=True)).astype(int)
    low_readings, upper_readings = LOWER[group], UPPER[group]
    minimum = np.take_along_axis(locations, group, axis=1)
    # Fill the highest-range slots first, always respecting the sum and bounds.
    capacity = upper_readings - low_readings
    descending_capacity = capacity[:, ::-1]
    prior = np.cumsum(descending_capacity, axis=1) - descending_capacity
    budget = (mean - lower_mean) * READINGS_PER_DAY
    addition = np.clip(budget[:, None] - prior, 0, descending_capacity)[:, ::-1]
    maximum = low_readings + addition
    centered = minimum - mean[:, None]
    delta = maximum - minimum
    v_low = (centered ** 2).sum(axis=1) / (READINGS_PER_DAY - 1)
    v_high = ((maximum - mean[:, None]) ** 2).sum(axis=1) / (READINGS_PER_DAY - 1)
    requested = (mean * flat[:, 3] / 100.) ** 2
    target = np.clip(requested, v_low, np.maximum(v_low, v_high))
    quadratic = (delta ** 2).sum(axis=1) / (READINGS_PER_DAY - 1)
    linear = 2 * (centered * delta).sum(axis=1) / (READINGS_PER_DAY - 1)
    increment = np.maximum(target - v_low, 0)
    # Stable positive root of a*t^2+b*t-increment=0; b >= 0 at the minimum.
    linear = np.maximum(linear, 0)
    denominator = linear + np.sqrt(linear ** 2 + 4 * quadratic * increment)
    mixing = np.divide(2 * increment, denominator, out=np.zeros_like(increment), where=denominator > 0)
    readings = np.clip(minimum + np.clip(mixing, 0, 1)[:, None] * delta, low_readings, upper_readings)
    actual_mean = readings.mean(axis=1)
    result = np.stack((actual_mean, ((readings >= 70) & (readings <= 180)).mean(axis=1) * 100,
                       (readings < 70).mean(axis=1) * 100,
                       readings.std(axis=1, ddof=1) / actual_mean * 100), axis=-1)
    diagnostics = {
        "version": SAMPLING_VERSION, "path_days": int(len(flat)), "readings_per_day": READINGS_PER_DAY,
        "constructed_days": int(len(flat)), "rejected_days": 0,
        "range_quantized_days": int(np.any(np.abs(result[:, 1:3] - flat[:, 1:3]) > 1e-8, axis=1).sum()),
        "mean_projected_days": int((np.abs(mean - flat[:, 0]) > 1e-8).sum()),
        "cv_projected_days": int((np.abs(result[:, 3] - flat[:, 3]) > 1e-7).sum()),
        "projected_days": int(np.any(np.abs(result - flat) > 1e-7, axis=1).sum()),
        "mean_absolute_change": np.abs(result - flat).mean(axis=0).tolist(),
        "maximum_absolute_change": np.abs(result - flat).max(axis=0).tolist(),
        "status": "Constrained research sensitivity; not validated physiology or calibrated probability paths",
        "cv_convention": "Sample standard deviation (ddof=1) of 96 constructed readings",
    }
    if return_readings:
        return result.reshape(*shape, 4), diagnostics, readings.reshape(*shape, READINGS_PER_DAY)
    return result.reshape(*shape, 4), diagnostics
