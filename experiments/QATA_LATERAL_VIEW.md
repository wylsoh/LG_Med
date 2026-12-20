# QaTa-COV19-v2 含侧位片（2026-12-20）

## 结论

QaTa-v2 里混有少量**真侧位**胸片，官方 readme 和分割论文都没声明。**文件名 `vp-ll` 不可靠**：本地 132 张带 `vp-ll` 的图逐张目视全是正位；真侧位几乎都在 `covid_*`（无体位标记）里。

## 目视确认的侧位

- 名单：`scripts/build_lung3_scope_labels.py` 里的 `LATERAL`，共 **41 张**，全在 train。
  - 40 张 `covid_*`，1 张 BIMCV（`sub-S10882_ses-E21824_run-1_bp-chest_vp-ap_cr`，文件名标 AP，实为侧位）。
- 这是下限：test 里未确认到侧位，但 BIMCV 部分没有完整扫过。
- 示例：`experiments/centroid_viz/lateral_groups.png`（原图 / GT 轮廓 / 原始 caption）。

## 文本怎么写

用的是和正位完全一样的模板，没有任何体位措辞（无 lateral / side view）。41 张的原始 caption：

| caption 方位子句 | 数量 |
|---|---:|
| all left lung and all right lung（Bilateral） | 28 |
| lower left lung（Unilateral） | 2 |
| upper left lung（Unilateral） | 2 |
| 其余 all/upper/middle/lower 混合 | 9 |

- 侧位里左右肺重叠，GT 常常铺满整个肺野，所以 caption 多为 "all left … all right"。
- 左右描述在侧位上没有解剖意义，位置信息不可靠。
- 做 lung3_scope 标签时，侧位保留原始 caption，不用 CXAS 肺野重算。

## 与正位配对

- 未发现配对：侧位基本是 `covid_*`，无患者号可匹配。
- BIMCV 的 v2 构建对同患者/同 session/同 run 做过去重（OSegNet 论文）。

## 出处

| 来源 | 说法 |
|---|---|
| Degerli et al., Reliable COVID-19 Detection, ICIP 2021（[arXiv 2101.12254](https://arxiv.org/abs/2101.12254)） | "COVID-19 samples include CXRs both from lateral and frontal views"（v1 分类、对照组选择语境） |
| Kaggle readme / Health Inf Sci Syst 2021 / OSegNet（[arXiv 2202.10185](https://arxiv.org/abs/2202.10185)） | 均未提体位 |
| BIMCV-COVID19+（[arXiv 2006.01174](https://arxiv.org/abs/2006.01174)） | 体位由 EfficientNet 自动估计，只分 frontal / lateral，会有误判（本地 `vp-ll` 全为正位即是例证） |
| [RadHarmony](https://f10409.github.io/RadHarmony/reference/datasets/cxr-boxes-masks/qata_cov19.html) | 直接按文件名 `vp-ll` 解析为 LATERAL（本地数据显示这会错） |

未查到 LViT / LanGuideMedSeg 等分割工作讨论过这一点。

## 备注

- 侧位 ≥41 张，约占 0.4%，对整体 Dice 影响很小。
- 若论文提及：引用 BIMCV 体位说明，并注明 QaTa 官方未声明、文件名体位标记不可靠。
