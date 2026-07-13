from data import BreastDCEMRI
from engine import train

from configs import TrainingConfigs as Configs

print("Initializing...")

# load configs
training_cfgs = Configs.from_arguments()

# load datasets
training_dataset = BreastDCEMRI.from_directory(training_cfgs.data_dir, training_cfgs.batch_size, group_size=training_cfgs.group_size, meta_file=training_cfgs.meta_file, sampled_slices_per_tp=training_cfgs.sampled_slices_per_tp)

# train
train(training_cfgs, training_dataset)
print("Done!")
