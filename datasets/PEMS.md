# PEMS-BAY · 旧金山湾区

[Data and graph / 数据与图](https://github.com/liyaguang/DCRNN) · [DCRNN paper / 论文](https://arxiv.org/abs/1707.01926) · [Caltrans PeMS](https://pems.dot.ca.gov/)

The DCRNN benchmark uses `pems-bay.h5`, five-minute speeds from 325 Bay Area sensors in 2017. The [paper](https://arxiv.org/pdf/1707.01926#page=5) calls the period six months but gives January 1 through May 31. Record the actual first and last timestamps of your copy. The [STEP paper, Table 1](https://arxiv.org/pdf/2206.09113) describes a release with 52,116 time steps. Separate this benchmark from PEMS04/08 flow and PEMS-SF occupancy.

该基准使用 2017 年湾区 325 个传感器的车速，每 5 分钟一次。DCRNN 论文称数据覆盖六个月，但列出的日期为 1 月 1 日至 5 月 31 日。请从实际文件读取起止时间并记录总步数。STEP 论文列出的版本为 52,116 步。PEMS04/08 常用于流量预测，PEMS-SF 则记录占有率，不能直接比较误差。

## Reproduction / 复现

- Match the sensor IDs to the graph. The [DCRNN generator](https://github.com/liyaguang/DCRNN/blob/master/scripts/generate_training_data.py) takes 12 input steps and 12 targets and splits ordered windows approximately 70/10/20 for training, validation and testing.
- Report MAE, RMSE and MAPE separately at 15, 30 and 60 minutes. Document [missing and zero-value masks](https://github.com/liyaguang/DCRNN/blob/master/lib/metrics.py).
- 对齐传感器 ID 与邻接矩阵。按时间顺序将 12 步输入、12 步目标的样本窗口约按 70%、10%、20% 划分。分别报告三个步长的指标与掩码规则。

The [local PeMS-M archive](resources/PeMS-M.zip) is a separate resource. 本地 PeMS-M 压缩包需与 PEMS-BAY 区分。
