"""
Temporal autocorrelation of the noise in the MDTB data (Fig 4a).
Computes the covariance between the residual patterns of the tasks in each run, in presentation order,
and saves it to eval_tsvs/temporal_autocorrelation_cov.npy (subjects x runs x position x position).
The contrast variance by task distance is plotted in paper_figures/3.experimental_design.ipynb.
"""
import os
import numpy as np
from Functional_Fusion.dataset import DataSetMDTB
import OptimalBattery.util as ut
from OptimalBattery.global_config import data_dir, repo_dir

# Load the activity patterns per task and run (cortex), relative to rest
dataset = DataSetMDTB(f'{data_dir}/FunctionalFusion_new/MDTB')
data, info = dataset.get_data(space='fs32k', ses_id='ses-s1', type='TaskRun', subj=None)
data, info = ut.recenter_data(data, info, center_full_code='rest_task', keep_center=True)
data = np.nan_to_num(data)

# Remove the mean of each task across runs, leaving the run-specific residuals
for cond in np.unique(info['cond_num']):
    rows = (info['cond_num'] == cond).values
    data[:, rows, :] -= data[:, rows, :].mean(axis=1, keepdims=True)

# Sort the tasks of each run into the order in which they were presented
mdtb_task_order = ut.load_mdtb_task_order()
data, info = ut.sort_by_presentation_order(data, info, mdtb_task_order)
runs = np.unique(info['run'])
n_sub = data.shape[0]
n_tasks = len(np.unique(info['task_num_orig']))

# Covariance (across vertices) between the tasks of a run: subjects x runs x position x position
cov = np.zeros((n_sub, len(runs), n_tasks, n_tasks))
for s in range(n_sub):
    for r, run in enumerate(runs):
        cov[s, r] = np.cov(data[s, info['run'].values == run, :])
cov[cov == 0] = np.nan         # rest is all zeros after recentering: ignore it

np.save(os.path.join(repo_dir, 'eval_tsvs', 'temporal_autocorrelation_cov.npy'), cov)
