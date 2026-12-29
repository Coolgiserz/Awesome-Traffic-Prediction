# NYC-Taxi · 纽约出租车

[TLC trip records and data dictionaries / 行程与数据字典](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [UniST](https://arxiv.org/abs/2402.11838)

TLC publishes trips by month and service. Choose a service such as yellow or green taxi and match each file to its data dictionary. Aggregate pickups to predict demand, or count origin–destination pairs to predict flows. Trip duration is a separate target.

纽约市出租车和豪华轿车管理局按月、按服务类别发布行程。先选定黄色或绿色出租车等服务类别，再核对当期数据字典。按上车地点汇总可预测需求，按起讫点对汇总可预测 OD 流量。行程用时是另一项任务。

## Published versions / 论文版本

| Version / 版本 | Period / 时间范围 | Grid / 网格 | Interval / 粒度 |
| --- | --- | --- | --- |
| [UniST · TaxiNYC-1](https://arxiv.org/pdf/2402.11838#page=12) | 2016-01-01 – 2016-02-29 | 16 × 12 | 30 min |
| [UniST · TaxiNYC-2](https://arxiv.org/pdf/2402.11838#page=12) | 2015-01-01 – 2015-03-01 | 20 × 10 | 30 min |

[UniST](https://arxiv.org/pdf/2402.11838#page=11) partitions each timeline into 70% training, 15% validation and 15% testing, removes overlapping boundary sequences and evaluates in the original units.

UniST 按时间顺序划分 70% 训练、15% 验证、15% 测试，移除跨越切分边界的序列，在反归一化后计算误差。

## Reproduction / 复现

Specify the zone lookup or grid, month range, time zone, aggregation interval and chronological split dates. Use only information available at forecast time. The TaxiNYC variants in UniST use different periods and grids, so report the exact variant alongside the error metrics and zero-demand mask.

记录分区表或网格、月份、时区、聚合间隔及按时间切分的边界。预测时只使用当时已知的信息。UniST 的 TaxiNYC 版本具有不同时间范围和网格，报告误差指标时需同时注明版本与零需求掩码。

![NYC Taxi trips / 出租车行程](images/nyc-taxi.svg)
