# Localization evaluation (boundary-deemphasized)

n=512 · coarse=8×8 · soft_loc = bboxIoU≥0.3 OR centroid∈GT OR cent_dist<0.15  
**Dice (ref) 单位：%**

| Model | soft_loc↑ | cent∈GT↑ | hit_any↑ | bbox_IoU↑ | coarse_IoU↑ | side_acc↑ | cent_dist↓ | Dice% (ref) | loc_score↑ |
|-------|----------:|---------:|---------:|----------:|------------:|----------:|-----------:|------------:|-----------:|
| pct10 | 0.971 | 0.121 | 0.984 | 0.777 | 0.805 | 0.820 | 0.032 | **81.9** | **0.736** |
| pct100_ref | 0.984 | 0.172 | 0.990 | 0.836 | 0.851 | 0.871 | 0.026 | **85.5** | **0.771** |

## Metric meanings

- **soft_loc**: coarse localization success (main ranking signal)
- **cent∈GT**: predicted mask centroid lands inside GT
- **hit_any**: any pixel overlap
- **bbox_IoU**: box overlap — location/extent without contour fidelity
- **coarse_IoU**: IoU on 8×8 pooled masks — weakens edge precision
- **side_acc**: left/right/both laterality match
- **cent_dist**: normalized centroid distance (lower better)
- **Dice%**: classic overlap ×100（reference only）
