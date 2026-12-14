"""Run from top folder using python -m scripts.process_data"""

import numpy as np
import config as cfg

raw_data = np.load("./data/data_raw.npy")

# discard the first [discard] time units (the transient)
t = np.arange(0, cfg.n, cfg.h)
discard_mask = t < cfg.discard
data = raw_data[~discard_mask]
new_t = t[~discard_mask]

# train test split
kept_time_units = max(new_t) - min(new_t) - cfg.gap
last_train_point = kept_time_units * (1 - cfg.test_size) + min(new_t)
train_mask = new_t <= last_train_point
# this leaves a [gap] time unit gap between train and test
test_mask = new_t >= last_train_point + cfg.gap
# split and downsample to smallest modeled step size
train = data[train_mask][::cfg.save_every]
test = data[test_mask][::cfg.save_every]

np.save("./data/train.npy", train)
np.save("./data/test.npy", test)

print(f"Successfully saved train and test data. Shapes are train: {np.shape(train)} and test: {np.shape(test)}")