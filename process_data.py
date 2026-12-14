import numpy as np
from config import *

raw_data = np.load("./data/data_raw.npy")

# discard the first [discard] time units (the transient)
t = np.arange(0, n, h)
discard_mask = t < discard
data = raw_data[~discard_mask]
new_t = t[~discard_mask]

# downsample to smallest modeled step size
x = data[:, 0][::save_every]
y = data[:, 1][::save_every]
z = data[:, 2][::save_every]

# train test split
print(min(t), max(t))

# find ks for pair creation
ks = []
for step_size in step_sizes:
    k = step_size / save_every

