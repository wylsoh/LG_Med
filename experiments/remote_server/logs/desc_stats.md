# 描述性统计报告


########################################################################
# SPLIT: TRAIN  (n=7145)
########################################################################

## 1. 规模与缺失
------------------------------------------------------------
行数: 7145
唯一图片: 7145
缺失值列: {'quantity': 11, 'locations': 7}

## 2. 第1句·性质 (sentence_1_nature)
------------------------------------------------------------
  Bilateral pulmonary infection: 5663 (79.3%)
  Unilateral pulmonary infection: 1482 (20.7%)
(解析 nature: 0=单侧 1=双侧)
  1: 5663 (79.3%)
  0: 1482 (20.7%)

## 3. 第2句·数量 (sentence_2_quantity)
------------------------------------------------------------
  two infected areas: 5263 (73.7%)
  one infected area: 1433 (20.1%)
  three infected areas: 365 (5.1%)
  four infected areas: 59 (0.8%)
  five infected areas: 6 (0.1%)
  two one infected area: 5 (0.1%)
  two infected area: 5 (0.1%)
  one infected areas: 3 (0.0%)
  oneinfected areas: 2 (0.0%)
  six infected areas: 1 (0.0%)
  one  infected areas: 1 (0.0%)
  thrr infected areas: 1 (0.0%)
  threeinfected areas: 1 (0.0%)
(解析 quantity: 文本词 one=1..four=4)
  2.0: 5268 (73.7%)
  1.0: 1442 (20.2%)
  3.0: 365 (5.1%)
  4.0: 59 (0.8%)
  None: 11 (0.2%)
quantity 解析失败数: 11

## 4. 第3句·位置 (sentence_3_location) Top15
------------------------------------------------------------
--- 最常用的前15个位置句 ---
  [1984 (27.8%)] all left lung and all right lung
  [1502 (21.0%)] lower left lung and lower right lung
  [548 (7.7%)] lower right lung
  [395 (5.5%)] lower left lung
  [281 (3.9%)] all left lung and lower right lung
  [228 (3.2%)] middle lower left lung and lower right lung
  [147 (2.1%)] middle left lung
  [136 (1.9%)] middle right lung
  [121 (1.7%)] middle lower left lung and middle lower right lung
  [119 (1.7%)] all left lung and middle lower right lung
  [79 (1.1%)] middle left lung and middle right lung
  [73 (1.0%)] upper lower left lung and lower right lung
  [65 (0.9%)] lower left lung and all right lung
  [61 (0.9%)] middle lower left lung
  [61 (0.9%)] all left lung and upper middle lower right lung

## 5. 位置句提到区域数 (num_regions)
------------------------------------------------------------
  2: 5511 (77.1%)
  1: 1627 (22.8%)
  0: 7 (0.1%)
location 解析失败数: 7

## 6. 肺区 Zone 出现频次 (每图含该区比例)
------------------------------------------------------------
  UL: 3238 (45.3%)
  ML: 3730 (52.2%)
  LL: 5648 (79.0%)
  UR: 2833 (39.7%)
  MR: 3216 (45.0%)
  LR: 5947 (83.2%)

## 7. 数量词 vs 区域数一致性
------------------------------------------------------------
可比样本: 7127
一致: 6515 (91.4%)
不一致: 612 (8.6%)
交叉表 (行=quantity 文本词, 列=num_regions):
num_regions     1     2
quantity               
1.0          1429     7
2.0           181  5086
3.0            15   350
4.0             0    59

## 8. 文本长度统计 (字符数)
------------------------------------------------------------
  完整描述: 均值=84.4 中位=84 最大=118
  性质句: 均值=29.2 中位=29 最大=30
  数量句: 均值=17.9 中位=18 最大=21
  位置句: 均值=32.3 中位=32 最大=65

########################################################################
# SPLIT: TEST  (n=2113)
########################################################################

## 1. 规模与缺失
------------------------------------------------------------
行数: 2113
唯一图片: 2113
缺失值列: {'quantity': 1, 'locations': 1}

## 2. 第1句·性质 (sentence_1_nature)
------------------------------------------------------------
  Bilateral pulmonary infection: 1675 (79.3%)
  Unilateral pulmonary infection: 438 (20.7%)
(解析 nature: 0=单侧 1=双侧)
  1: 1675 (79.3%)
  0: 438 (20.7%)

## 3. 第2句·数量 (sentence_2_quantity)
------------------------------------------------------------
  two infected areas: 1594 (75.4%)
  one infected area: 361 (17.1%)
  three infected areas: 94 (4.4%)
  one infected areas: 56 (2.7%)
  four infected areas: 7 (0.3%)
  oneinfected areas: 1 (0.0%)
(解析 quantity: 文本词 one=1..four=4)
  2.0: 1594 (75.4%)
  1.0: 417 (19.7%)
  3.0: 94 (4.4%)
  4.0: 7 (0.3%)
  None: 1 (0.0%)
quantity 解析失败数: 1

## 4. 第3句·位置 (sentence_3_location) Top15
------------------------------------------------------------
--- 最常用的前15个位置句 ---
  [648 (30.7%)] all left lung and all right lung
  [267 (12.6%)] lower left lung and lower right lung
  [134 (6.3%)] lower right lung
  [82 (3.9%)] lower left lung
  [67 (3.2%)] middle left lung
  [62 (2.9%)] middle lower left lung and middle lower right lung
  [59 (2.8%)] all left lung and lower right lung
  [43 (2.0%)] middle lower left lung and lower right lung
  [42 (2.0%)] middle left lung and middle right lung
  [37 (1.8%)] middle left lung and lower right lung
  [37 (1.8%)] lower left lung and middle lower right lung
  [33 (1.6%)] all left lung and middle lower right lung
  [29 (1.4%)] upper middle left lung and upper middle right lung
  [27 (1.3%)] upper left lung
  [25 (1.2%)] middle lower left lung

## 5. 位置句提到区域数 (num_regions)
------------------------------------------------------------
  2: 1666 (78.8%)
  1: 446 (21.1%)
  0: 1 (0.0%)
location 解析失败数: 1

## 6. 肺区 Zone 出现频次 (每图含该区比例)
------------------------------------------------------------
  UL: 1090 (51.6%)
  ML: 1340 (63.4%)
  LL: 1542 (73.0%)
  UR: 954 (45.1%)
  MR: 1184 (56.0%)
  LR: 1647 (77.9%)

## 7. 数量词 vs 区域数一致性
------------------------------------------------------------
可比样本: 2111
一致: 1977 (93.7%)
不一致: 134 (6.3%)
交叉表 (行=quantity 文本词, 列=num_regions):
num_regions    1     2
quantity              
1.0          413     3
2.0           30  1564
3.0            2    92
4.0            0     7

## 8. 文本长度统计 (字符数)
------------------------------------------------------------
  完整描述: 均值=85.0 中位=84 最大=116
  性质句: 均值=29.2 中位=29 最大=30
  数量句: 均值=17.9 中位=18 最大=20
  位置句: 均值=32.9 中位=32 最大=62

########################################################################
# SUMMARY train vs test
########################################################################
train n= 7145 | quantity分布=1:1442, 2:5268, 3:365, 4:59, None:11
test  n= 2113 | quantity分布=1:417, 2:1594, 3:94, 4:7, None:1