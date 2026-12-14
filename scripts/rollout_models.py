"""Run from top folder using python -m scripts.rollout_models"""

import numpy as np
import config as cfg
from src.poly_step_model import PolyStepModel
from src.rollout import rollout

# time spacing of data to pass into PolyStepModels
data_step_size = min(cfg.step_sizes)

# data
train = np.load("./data/train.npy")
test = np.load("./data/test.npy")

N_test, _ = np.shape(test)
max_starting_idx = round(N_test - 1 - cfg.T / data_step_size)
initial_state_idx = np.round(np.linspace(0, max_starting_idx, 1000)).astype(int)
initial_states = test[initial_state_idx]

for step_size in cfg.step_sizes:
    # build model with step_size
    model = PolyStepModel(step_size, cfg.degree, data_step_size)

    # fit model
    model.fit(train)

    # rollout to T and save results
    state_history, lead_times = rollout(model, initial_states, cfg.T)
    np.savez(f"./data/rollout_step_size{step_size}_deg{cfg.degree}", state_history=state_history, lead_times=lead_times, initial_state_idx=initial_state_idx)

print(f"Successfully rolled out all {len(cfg.step_sizes)} models to time {cfg.T}!")