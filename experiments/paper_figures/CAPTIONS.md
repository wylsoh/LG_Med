# Combo figures, last accepted versions

QaTa-COV19 train split, 7145 images. Height is lung-relative: 0 = apex, 1 = base. Viewer left/right.

Regenerate:

```bash
python3 experiments/paper_figures/plot_caption_zone_combo.py
python3 experiments/paper_figures/plot_lung_thirds_combo.py
python3 experiments/paper_figures/plot_all_infection_lr_combo.py
```

## Fig. 18. Caption zone labels

File: `fig18_caption_zone_combo.png`  
Script: `plot_caption_zone_combo.py`

Infection location implied by the original captions, restricted to sides whose caption names only one zone. Left and right panels show lung-relative centroid density. The centre panel overlays the mean infection masks of those exclusive cases, with zone contours. Upper cases sit near the apex. Middle and lower captions occupy almost the same height: overlap 0.66 on the left lung and 0.82 on the right lung. Median heights are 0.20 / 0.53 / 0.60 on the left and 0.22 / 0.58 / 0.61 on the right.

## Fig. 23. Lung-third zone labels

File: `fig23_lung_thirds_combo.png`  
Script: `plot_lung_thirds_combo.py`

Same layout after rewriting exclusive zone labels from GT occupancy in lung-relative thirds, using the 1% area rule. Middle and lower no longer overlap (0.00 / 0.00). Median heights are about 0.13 / 0.53 / 0.76. Exclusive single-zone counts drop, because most masks occupy more than one third: left 89 / 382 / 59, right 56 / 261 / 85.

## Fig. 24. All infection, left and right separately

File: `fig24_all_infection_lr_combo.png`  
Script: `plot_all_infection_lr_combo.py`

Unzoned infection distribution. Side panels show all side centroids, not caption subsets. Both lungs are bimodal: left modes 0.41 / 0.59, median 0.47, n = 6347; right modes 0.40 / 0.61, median 0.52, n = 6415. The centre panel is a mean-occupancy heatmap of all infection masks. Dotted lines mark lung-relative thirds. The two centroid modes both fall inside the middle third.
