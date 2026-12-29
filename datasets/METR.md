# METR-LA · 洛杉矶

[Data and training code / 数据与训练代码](https://github.com/liyaguang/DCRNN) · [DCRNN paper / 论文](https://arxiv.org/abs/1707.01926) · [Benchmark / 评测](../README.md#benchmark-matrix)

The DCRNN release contains five-minute road speeds from 207 loop detectors in Los Angeles County. The paper reports March 1 through June 30, 2012. The file `metr-la.h5` stores time by sensor. Preserve the column order when loading the distance graph. A one-week Los-loop slice with interpolated values uses a different protocol.

DCRNN 版本覆盖洛杉矶县 207 个线圈检测器，论文报告的采集期为 2012 年 3 月 1 日至 6 月 30 日。每 5 分钟记录一次车速。读取距离图时，节点顺序必须与数据文件的传感器列顺序一致。采用一周数据并插值的 Los-loop 实验需单独列出。

## Reproduction / 复现

- Use the [sample generator](https://github.com/liyaguang/DCRNN/blob/master/scripts/generate_training_data.py) with 12 history and 12 future steps. It splits **windows** chronologically, approximately 70% train, 10% validation and 20% test.
- Report MAE, RMSE and MAPE at steps 3, 6 and 12. Record the exact sample boundaries, normalization fit and [masking rule](https://github.com/liyaguang/DCRNN/blob/master/lib/metrics.py).
- 使用 12 步历史预测未来 12 步，按时间顺序将样本窗口约按 70%、10%、20% 分给训练、验证、测试集。第 3、6、12 步对应 15、30、60 分钟。记录实际切分时间、标准化参数的拟合范围及零值和缺失值的处理规则。

![METR-LA sensor network / 传感器分布](images/metr-la.png)
