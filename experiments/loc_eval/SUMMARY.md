# Localization evaluation (boundary-deemphasized)

n=512 · coarse=8×8 · soft_loc = bboxIoU≥0.3 OR centroid∈GT OR cent_dist<0.15

| Model | soft_loc↑ | cent∈GT↑ | hit_any↑ | bbox_IoU↑ | coarse_IoU↑ | side_acc↑ | cent_dist↓ | Dice (ref) | loc_score↑ |
|-------|----------:|---------:|---------:|----------:|------------:|----------:|-----------:|-----------:|-----------:|
| mix00 | 0.984 | 0.172 | 0.990 | 0.836 | 0.851 | 0.871 | 0.026 | 0.855 | **0.771** |
| mix15 | 0.986 | 0.162 | 0.992 | 0.841 | 0.855 | 0.889 | 0.025 | 0.857 | **0.773** |
| exp4_d2 | 0.984 | 0.189 | 0.988 | 0.853 | 0.860 | 0.883 | 0.024 | 0.857 | **0.779** |

## Metric meanings

- **soft_loc**: coarse localization success (main ranking signal)
- **cent∈GT**: predicted mask centroid lands inside GT
- **hit_any**: any pixel overlap
- **bbox_IoU**: box overlap — location/extent without contour fidelity
- **coarse_IoU**: IoU on 8×8 pooled masks — weakens edge precision
- **side_acc**: left/right/both laterality match
- **cent_dist**: normalized centroid distance (lower better)
- **Dice**: classic overlap (reference only)
