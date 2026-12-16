# Quick script to approximate the global attractor radius from our one long trajectory

import numpy as np
import config as cfg

raw_data = np.load("./data/data_raw.npy")

# discard the first [discard] time units (the transient)
t = np.arange(0, cfg.n, cfg.h)
discard_mask = t < cfg.discard
data = raw_data[~discard_mask]
new_t = t[~discard_mask]

# estimate variances
sigma2_x = np.var(data[:, 0], ddof=1)
sigma2_y = np.var(data[:, 1], ddof=1)
sigma2_z = np.var(data[:, 2], ddof=1)

# estimate global attractor radius
global_rad = np.sqrt(2 * (sigma2_x + sigma2_y + sigma2_z))

np.save("./data/global_rad", np.array(global_rad))