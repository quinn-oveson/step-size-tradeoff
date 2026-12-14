import numpy as np

def rollout_rmse(state_history, initial_state_idx, k, test):
    offsets = k*np.arange(len(state_history))
    # combine starting idx with offsets to get indicies for test
    idx = offsets[:, None] + initial_state_idx[None, :]
    # this is now a 3d array perfect to compare state_history to
    true = test[idx]
    errors = np.linalg.norm(state_history - true, axis=2)
    rmses = np.sqrt(np.nanmean(errors**2, axis=1))
    # find fraction of diverged forecasts at each time step
    nan_fraction = np.mean(np.isnan(errors), axis=1)
    return rmses, nan_fraction