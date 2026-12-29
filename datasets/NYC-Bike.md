# NYC-Bike · 纽约共享单车

[Citi Bike system data / 原始行程](https://citibikenyc.com/system-data) · [ST-ResNet](https://arxiv.org/abs/1610.00081) · [UniST](https://arxiv.org/abs/2402.11838)

Citi Bike provides trip records with start and end times and stations. For station demand, count departures and returns separately. For grid forecasting, fix the extent, resolution and cell assignment before aggregation. BikeNYC in ST-ResNet and the two BikeNYC variants in UniST have different preprocessing choices.

纽约 Citi Bike 提供骑行起止时间及站点记录。研究站点需求时分别统计借出量和归还量。采用网格时先固定范围、分辨率与站点映射。ST-ResNet 的 BikeNYC 与 UniST 的两个版本需分别注明预处理方式。

## Published versions / 论文版本

| Version / 版本 | Period / 时间范围 | Grid / 网格 | Interval / 粒度 |
| --- | --- | --- | --- |
| [ST-ResNet · BikeNYC](https://arxiv.org/pdf/1610.00081#page=5) | 2014-04-01 – 2014-09-30 | 16 × 8 | 60 min |
| [UniST · BikeNYC-1](https://arxiv.org/pdf/2402.11838#page=12) | 2016-08-01 – 2016-09-29 | 16 × 8 | 60 min |
| [UniST · BikeNYC-2](https://arxiv.org/pdf/2402.11838#page=12) | 2016-07-01 – 2016-08-29 | 10 × 20 | 30 min |

ST-ResNet reserves the final 10 days for testing. [UniST](https://arxiv.org/pdf/2402.11838#page=11) partitions the timeline into 70% training, 15% validation and 15% testing, discarding sequences that cross boundaries.

ST-ResNet 用最后 10 天测试，其余数据用于训练。UniST 按时间顺序划分 70% 训练、15% 验证、15% 测试，并移除跨越切分边界的序列。

## Reproduction / 复现

Record months, time zone, station changes, aggregation interval, chronological split dates and prediction horizons. Distinguish missing records from observed zero demand. For MAPE, specify how zero targets are handled.

注明数据月份、时区、站点变动、时间粒度、训练与测试边界和预测步长。区分记录缺失与真实零需求，并说明 MAPE 对零值的处理。

![NYC Bike sharing system / 共享单车](images/nyc-bike.svg)
