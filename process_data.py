import numpy as np
from config import *
import pandas as pd

raw_data = np.load("./data/data_raw.npy")

# discard the first [discard] time units (the transient)
t = np.arange(0, n, h)
discard_mask = t < discard
data = raw_data[~discard_mask]
new_t = t[~discard_mask]

# train test split
kept_time_units = max(new_t) - min(new_t) - gap
last_train_point = kept_time_units * 0.8 + min(new_t)
train_mask = new_t <= last_train_point
# this leaves a [gap] time unit gap between train and test
test_mask = new_t >= last_train_point + gap
# split and downsample to smallest modeled step size
train = data[train_mask][::save_every]
test = data[test_mask][::save_every]

np.save("./data/train.npy", train)
np.save("./data/test.npy", test)

print(f"Successfully saved train and test data. Shapes are train: {np.shape(train)} and test: {np.shape(test)}")