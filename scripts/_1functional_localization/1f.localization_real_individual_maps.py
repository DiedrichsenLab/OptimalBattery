# Supplementary figure: individual cerebellar language ROIs for the two subjects with the highest fSNR,
# using the single-contrast localizer with a fixed threshold (top row) and the multi-task localizer (bottom row).
# Uses the same localizers, threshold matching and fSNR estimate as 1d.localization_real.py.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq
import torch as pt
import nitools as nt
import SUITPy as suit
import Functional_Fusion.atlas_map as am
import Functional_Fusion.reliability as rel
from Functional_Fusion.dataset import DataSetLanguage
import OptimalBattery.evaluate as ev
import OptimalBattery.util as ut
import OptimalBattery.construct as ct
from OptimalBattery.global_config import save_dir, data_dir

save_plot = False
n_show = 2  # number of subjects to show (highest fSNR)

############## Load data ##############
space = 'SUIT3'
atlas, _ = am.get_atlas(atlas_str=space)
subj = ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10',
        'sub-12', 'sub-13', 'sub-14', 'sub-15', 'sub-16', 'sub-17', 'sub-18', 'sub-19']

lang_dataset = DataSetLanguage(f'{data_dir}/FunctionalFusion_new/Language')
data_run, info_run = lang_dataset.get_data(space=space, ses_id='ses-localizer', type='CondRun', subj=subj)
data_run[np.isnan(data_run)] = 0
data_all, info_all = lang_dataset.get_data(space=space, ses_id='ses-localizer', type='CondAll', subj=subj)
data_all[np.isnan(data_all)] = 0
task_names_s1 = info_all['task_name'].unique()

############## Coarse parcellation and field of view (right cerebellar hemisphere) ##############
atlas_dir = f'{data_dir}/FunctionalFusion_new/Atlases/tpl-SUIT'
model_type = 'atl-NettekovenSym32'
parcelation_32 = atlas.read_data(f'{atlas_dir}/{model_type}_space-SUIT_probseg.nii')
labels = nt.read_lut(f'{atlas_dir}/{model_type}.lut')[2][1:]
region_mapping = {
    1: ['M1L', 'M2L', 'M3L', 'M4L'], 2: ['A1L', 'A2L', 'A3L'], 3: ['D1L', 'D2L', 'D3L', 'D4L'],
    4: ['S1L', 'S2L', 'S3L', 'S4L', 'S5L'], 5: ['M1R', 'M2R', 'M3R', 'M4R'], 6: ['A1R', 'A2R', 'A3R'],
    7: ['D1R', 'D2R', 'D3R', 'D4R'], 8: ['S1R', 'S2R'], 9: ['S3R', 'S4R', 'S5R']
}
coarse_parcelation = ut.combine_parcellation_regions(parcelation_32, labels, region_mapping)
fov = np.isin(coarse_parcelation, np.arange(5, 10)).astype(int)

device = pt.device('cuda' if pt.cuda.is_available() else 'cpu')
data_all = pt.tensor(data_all, dtype=pt.float32, device=device)
data_run = pt.tensor(data_run, dtype=pt.float32, device=device)
parcelation = pt.tensor(coarse_parcelation, dtype=pt.float32, device=device)
ROI_mask = pt.tensor(fov, dtype=pt.float32, device=device)
condition_df = ct.get_condition_indices(info_run, task_column_name='task_name', cond_column_name='task_name')

############## Multi-task localizer ##############
multi_combo = ['tongue_movement', 'theory_of_mind', 'demand_grid', 'sentence_reading', 'spatial_navigation']
multi_combination = info_all.index[info_all["task_name"].isin(multi_combo)].tolist()
_, _, Uhats_multi_collapsed = ev.real_localization_multi(
    combination=multi_combination, task_names_s1=task_names_s1, condition_df=condition_df, ROI_mask=ROI_mask,
    data_train=data_run, data_vs=data_all, parcellation_vs=parcelation, parcel_interest_idx=4)
avg_size = Uhats_multi_collapsed.sum(axis=1).mean()

############## Single-contrast localizer, fixed threshold matched to the multi-task ROI size ##############
single_combo_indices = info_all.index[info_all["task_name"].isin(['sentence_reading', 'nonword_reading'])].tolist()
regs = ct.build_combination_regressors(single_combo_indices, condition_df=condition_df, localizer_time=8)
regs = [sorted(r) for r in regs]
sentence_data = data_run[:, regs[0], :].cpu().numpy()
nonword_data = data_run[:, regs[1], :].cpu().numpy()

def size_diff(th):
    sizes = [ev.thresholded_t_contrast(sentence_data[i], nonword_data[i], threshold=th, mode='absolute')[0, :].sum().item()
             for i in range(sentence_data.shape[0])]
    return np.mean(sizes) - avg_size
best_th_fixed = brentq(size_diff, 0.01, 50.0)
contrasts_fixed = pt.stack([ev.thresholded_t_contrast(sentence_data[i], nonword_data[i], threshold=best_th_fixed, mode='absolute')[0]
                            for i in range(sentence_data.shape[0])]) * ROI_mask
contrasts_fixed = contrasts_fixed.cpu().numpy()

############## fSNR (as in 1d: all tasks except the two localizer tasks) ##############
mask_fsnr = ~info_run["cond_code"].isin(["sentence", "noword"])
info_fsnr = info_run[mask_fsnr]
n_cond, n_part = info_fsnr['cond_num'].nunique(), info_fsnr['run'].nunique()
var = rel.decompose_subj_group(data_run[:, mask_fsnr.values, :].cpu().numpy(),
                               np.tile(np.arange(1, n_cond + 1), n_part), np.repeat(np.arange(1, n_part + 1), n_cond),
                               separate='subject_wise', subtract_mean=False)
fsnr = var[:, 0] + var[:, 1]
show = np.argsort(fsnr)[::-1][:n_show]
print('Subjects shown (highest fSNR):', [(subj[s], round(fsnr[s], 4)) for s in show])

############## Plot: rows = localizer, columns = subjects ##############
rows = {'Contrast-fixed': (contrasts_fixed, '#005788'), 'Multi-task': (Uhats_multi_collapsed, '#A34700')}
fig, axes = plt.subplots(len(rows), n_show, figsize=(5 * n_show, 4.5 * len(rows)))
for r, (name, (masks, color)) in enumerate(rows.items()):
    cmap = LinearSegmentedColormap.from_list(name, ['#e6e6e6', color])
    for c, s in enumerate(show):
        roi = np.where(fov == 1, np.asarray(masks[s], dtype=float), np.nan)  # outside right hemisphere: not shown
        img = suit.flatmap.vol_to_surf(atlas.data_to_nifti(roi), space='SUIT', stats='nanmean', ignore_zeros=False)
        plt.sca(axes[r, c])
        suit.flatmap.plot(img, overlay_type='func', cscale=[0, 1], cmap=cmap, colorbar=False, new_figure=False)
        axes[r, c].axis('off')
        if r == 0:
            axes[r, c].set_title(f'{subj[s]} (fSNR = {fsnr[s]:.3f})')
        if c == 0:
            axes[r, c].text(-0.05, 0.5, name, transform=axes[r, c].transAxes, rotation=90, va='center', ha='right', fontsize=12)
plt.tight_layout()
if save_plot:
    fig.savefig(f"{save_dir}/single_vs_multi/individual_roi_maps.pdf", bbox_inches='tight')
plt.show()
