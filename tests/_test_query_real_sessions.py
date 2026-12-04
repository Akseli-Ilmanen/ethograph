"""Check the query layer against plain xarray / pynapple on real sessions.

    python tests/_test_query_real_sessions.py <session.nc | pynapple folder | .nwb> [...]

For every feature and a spread of trials, the loader's trial read must be the
samples a direct read of the storage gives.
"""

from __future__ import annotations

import sys

import numpy as np
import pynapple as nap

from ethograph.io.data_loader import load_features_dataset
from ethograph.utils.xr_utils import get_time_coord, sel_valid


def check(path: str) -> None:
    result = load_features_dataset(path)
    loader, trials = result.data_loader, result.data_loader.trials
    picked = result.trial_ids[:: max(1, len(result.trial_ids) // 5)]
    n = 0
    for feature in loader.catalog.feature_choices():
        for trial in picked:
            on_trial = loader.at_trial(trial)
            pins = {dim: values[0] for dim, values in on_trial.feature_dims(feature).items() if values}
            got = on_trial.select(feature, pins)
            if result.dt is not None:
                da = result.dt.trial(trial)[feature]
                want, _ = sel_valid(da, {k: (v if k in da.coords else int(v)) for k, v in pins.items()})
                want_t = get_time_coord(da).values
            else:
                obj = result.pynapple_data.get(feature)
                if obj is None or trials is None or trials.index(trial) is None:
                    continue
                obj = obj.restrict(trials.window(trial))
                if len(obj) == 0:
                    assert got is None, (feature, trial)
                    continue
                want_t = obj.t - trials.start(trial)
                want = np.asarray(obj.values)
                if want.ndim > 1:
                    want = want.reshape(len(want), -1)[:, 0]
            assert got is not None, (feature, trial, pins)
            np.testing.assert_allclose(got.time, want_t, atol=1e-9, err_msg=f"{feature} trial {trial}")
            np.testing.assert_array_equal(got.data, want, err_msg=f"{feature} trial {trial}")
            n += 1
    clock = "inferred" if trials is not None and trials.inferred else "session"
    backend = "pynapple" if isinstance(result.pynapple_data, dict) else "xarray"
    print(f"ok  {n:4d} reads  {len(result.trial_ids):4d} trials  {backend:8s} {clock:8s} {path}")


if __name__ == "__main__":
    nap.nap_config.suppress_conversion_warnings = True
    for arg in sys.argv[1:]:
        check(arg)
