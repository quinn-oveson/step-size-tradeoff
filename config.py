"""
Settings for Models
"""
# model step sizes 
step_sizes = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]
# polynomial degree
degree = 4

"""
Settings for Data Generation
"""
# Lorenz parameters
sigma = 10
rho = 28
beta = 8/3

# RK4 internal step size
h = 0.001
# verification h
h_ver = 0.0001
h_ver2 = 0.00005

# initial point
p0 = [1, 1, 1]

# transient (how many time units to discard)
discard = 20

# gap between train and test in time units
gap = 3

# number of time units to run
n = 1000 + discard + gap
n_ver = 25.6

# save_every
save_every = round(min(step_sizes) / h)

# train-test split
test_size = 0.2

"""
Settings for Rollout
"""
# time to rollout to
T = 25.6
# threshold for marking forecasts as diverged (distance from origin)
divergence_threshold = 150