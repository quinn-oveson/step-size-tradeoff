import numpy as np
from config import divergence_threshold

def rollout(model, initial_states, max_lead_time):
    step_size = model.step_size
    num_iters = round(max_lead_time / step_size)
    lead_times = np.arange(num_iters + 1) * step_size
    current_states = initial_states.copy()
    state_history = [initial_states]
    norms = np.linalg.norm(current_states, axis=1)
    diverged = (norms > divergence_threshold) | (~np.isfinite(norms))
    for i in range(num_iters):
        # don't try to predict if every forecast has already diverged
        if not diverged.all():
            # predict the rows that still haven't diverged
            current_states[~diverged] = model.predict(current_states[~diverged])

        # check each row for divergence
        norms = np.linalg.norm(current_states, axis=1)
        diverged = (norms > divergence_threshold) | (~np.isfinite(norms))
        current_states[diverged] = np.nan

        # append to the history 
        state_history.append(current_states.copy())

    # stack the history into a 3d array    
    stacked_state_history = np.stack(state_history)
    return stacked_state_history, lead_times