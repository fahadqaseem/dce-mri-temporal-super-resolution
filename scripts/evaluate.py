from data import BreastDCEMRI
from engine import eval

from configs import EvalConfigs as Configs

print("Initializing...")

# load configs
eval_cfgs = Configs.from_arguments()

# load datasets
testing_dataset = BreastDCEMRI.from_directory(eval_cfgs.data_dir, eval_cfgs.batch_size, meta_file=eval_cfgs.meta_file, sampled_slices_per_tp=eval_cfgs.sampled_slices_per_tp, group_size=eval_cfgs.group_size)

# test
eval(eval_cfgs, testing_dataset)
print("Done!")
