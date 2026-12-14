"""Run from top folder using python -m scripts.fit_models"""

import numpy as np
from src.poly_step_model import PolyStepModel
import config as cfg

# time spacing of data to pass into PolyStepModels
data_step_size = min(cfg.step_sizes)

# data
train = np.load("./data/train.npy")
test = np.load("./data/test.npy")

# This will be a list of matricies where each matrix is the coefficients of a PolyStepModel
model_coeffs = []

# track train and test error
train_rmses = []
test_rmses = []

for step_size in cfg.step_sizes:
    # build model with step_size
    model = PolyStepModel(step_size, cfg.degree, data_step_size)

    # fit model and save coeffs in list
    model.fit(train)
    model_coeffs.append(model.coeffs)

    # find train and test rmse and save
    train_rmses.append(model.one_step_error(train))
    test_rmses.append(model.one_step_error(test))

# stack into 3d matrix
coeffs_stacked = np.stack(model_coeffs)

# save npz files
coeff_filename = f"./data/model_coeffs_deg{cfg.degree}.npz"
error_filename = f"./data/one_step_errors_deg{cfg.degree}.npz"
np.savez(coeff_filename, coeffs=coeffs_stacked, step_sizes=cfg.step_sizes)
np.savez(error_filename, train_rmse=train_rmses, test_rmse=test_rmses, step_sizes=cfg.step_sizes)

print("Training completed!")
print(f"Step sizes trained: {cfg.step_sizes}")
print(f"Train RMSEs: {train_rmses}")
print(f"Test RMSEs: {test_rmses}")