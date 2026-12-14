import numpy as np
import config as cfg
from src.rollout_rmse import rollout_rmse
import pandas as pd

# time spacing of data to calculate k from
data_step_size = min(cfg.step_sizes)

# load test data
test = np.load("./data/test.npy")

# loop through all the models run to create dataframes for each model
degrees = [3, 4]
model_dfs = []

for degree in degrees:
    for step_size in cfg.step_sizes:
        # build filename
        filename = f"./data/rollout_step_size{step_size}_deg{degree}.npz"

        # read in data
        rollout_data = np.load(filename)
        state_history = rollout_data["state_history"]
        lead_times = np.round(rollout_data["lead_times"], 2)
        initial_state_idx = rollout_data["initial_state_idx"]

        # calculate k
        k = round(step_size / data_step_size)

        # find error curve
        rmses, nan_fraction = rollout_rmse(state_history, initial_state_idx, k, test)

        # save data to dict
        model_dict = {"degree": [degree]*len(lead_times), "step_size": [step_size]*len(lead_times), 
                      "lead_time": lead_times, "rmse": rmses, "nan_fraction": nan_fraction}
        # this lets us add twin models to this dataframe later and distinguish between them
        model_dict["kind"] = ["poly"]*len(lead_times)

        # create dataframe from dict and add to list
        model_dfs.append(pd.DataFrame(model_dict))

concat_df = pd.concat(model_dfs, ignore_index=True)
filename = "./data/rollout_error_data.csv"
concat_df.to_csv(filename, index=False)

print(f"Successfully wrote rollout error data to {filename}!")