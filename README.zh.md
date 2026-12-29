# 交通流预测资源汇总

英文版：[README.md](./README.md)

![Datasets](https://img.shields.io/badge/dataset-v0.4-green) ![Papers](https://img.shields.io/badge/paper-v1.3-orange)
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]

本仓库汇总交通流预测相关资源，包括论文、数据集、教程、工具库与相关仓库等。

[打开中文站点](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/) · [全站搜索](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/search/) · [论文库](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/papers/) · [研究脉络](research-lineage.zh.md)

## 快速入门

- **初次了解交通预测**　从[奠基论文](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/landmarks/)读起，梳理网格建模、图学习和预训练的发展。
- **查找模型**　进入[论文库](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/papers/)，按缩写、作者、方法或数据集检索。
- **选择数据集**　对照[数据来源](#0x02-数据源)和[基准矩阵](#基准矩阵)，按空间单元、时间粒度与预测信号选择版本。
- **复现实验**　先查阅 [METR-LA](datasets/METR.md) 或 [PEMS-BAY](datasets/PEMS.md)，核对[评测协议](#0x07-基准与评测)，再运行 [DCRNN](https://github.com/liyaguang/DCRNN)。

<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->

- [0x00 论文](#0x00-论文)
  - [综述与相关方法](#综述与相关方法)
  - [经典与代表作](#经典与代表作)
  - [近期进展](#近期进展)
  - [全部论文（按年）](#全部论文按年)
- [0x01 教程](#0x01-教程)
  - [教材](#教材)
  - [博客](#博客)
- [0x02 数据源](#0x02-数据源)
  - [数据集](#数据集)
  - [ETA](#eta)
  - [网站](#网站)
- [0x03 工具库](#0x03-工具库)
- [0x04 会议与期刊](#0x04-会议与期刊)
- [0x05 研究团队](#0x05-研究团队)
  - [公司](#公司)
  - [高校](#高校)
- [0x06 相关仓库](#0x06-相关仓库)
- [0x07 基准与评测](#0x07-基准与评测)
  - [基准矩阵](#基准矩阵)
- [0x08 研究趋势](#0x08-研究趋势)
- [贡献](#贡献)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

## 0x00 论文

### 综述与相关方法

<!-- START AUTO TOPICS -->

- **综述** — 先比较任务定义、数据集和评测方法。
  - [Spatial-temporal graph neural network for traffic forecasting: An overview and open research issues](https://doi.org/10.1007/s10489-021-02587-w) (2022)
  - [Deep Learning for Spatio-Temporal Data Mining: A Survey](https://doi.org/10.1109/TKDE.2020.3025580) (2022)
  - [Graph Neural Network for Traffic Forecasting: A Survey](https://arxiv.org/abs/2101.11174) (2021)
  - [Urban flow prediction from spatiotemporal data using machine learning: A survey](https://www.sciencedirect.com/science/article/pii/S1566253519303094) (2020)
  - [Deep Learning on Traffic Prediction: Methods, Analysis and Future Directions](https://arxiv.org/abs/2004.08555) (2020)
- **统计方法** — 关注不确定性建模与多源数据融合。
  - [A generalized Bayesian traffic model](https://doi.org/10.1016/j.trc.2019.09.011) (2019)
  - [Probabilistic Data Fusion for Short-Term Traffic Prediction With Semiparametric Density Ratio Model](https://doi.org/10.1109/tits.2018.2866285) (2018)
- **时间序列预测** — 对照长序列预测与多变量基线。
  - [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/pdf/2012.07436.pdf) (2020)
  - [Context-aware Forecasting for Multivariate Stationary Time-series](https://openreview.net/pdf?id=B1xHUiC5tm) (2019)
- **时序网络嵌入** — 了解如何表示随时间变化的图结构。
  - [Discrete-time Temporal Network Embedding via Implicit Hierarchical Learning in Hyperbolic Space](https://doi.org/10.1145/3447548.3467422) (2021)

<!-- END AUTO TOPICS -->

### 经典与代表作

优先选取开辟研究方向或建立可复用基线的论文。先按年份列出奠基论文，再列出其他代表模型。入选依据是方法贡献和基准价值，引用量仅供参考。

<!-- START AUTO CURATED DIGEST TABLE -->

| 年份 | 论文 | 任务 | 方法标签 | 代码 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 2017 | [ST-ResNet](https://arxiv.org/pdf/1610.00081.pdf) | 城市流量预测 | Temporal Convolution | [复现](https://github.com/topazape/ST-ResNet) | AAAI · 用三个残差分支分别学习邻近、周期和趋势信息，预测网格流入量与流出量。 |
| 2018 | [DCRNN](https://arxiv.org/abs/1707.01926) | 交通速度预测 | Diffusion, Graph Convolution, RNN / LSTM, STGNN | [代码](https://github.com/liyaguang/DCRNN) | ICLR · 在有向路网上进行双向扩散，结合循环编码器和解码器预测多步交通速度。 |
| 2018 | [STGCN](https://doi.org/10.24963/ijcai.2018/505) | 交通速度预测 | Graph Convolution, STGNN | [代码](https://github.com/VeritasYin/STGCN_IJCAI-18) | IJCAI · 交替使用时间卷积与图卷积，无需循环层即可预测路段速度。 |
| 2019 | [ASTGCN](https://doi.org/10.1609/aaai.v33i01.3301922) | 交通流量预测 | Graph Convolution, Graph Attention, STGNN | [代码](https://github.com/guoshnBJTU/ASTGCN-2019-pytorch) | AAAI · 结合空间注意力、时间注意力和图卷积，刻画交通流随时间变化的相关性。 |
| 2019 | [Graph WaveNet](https://doi.org/10.24963/ijcai.2019/264) | 交通速度预测 | Graph Convolution, Temporal Convolution, Adaptive Graph, STGNN | [代码](https://github.com/nnzhan/Graph-WaveNet) | IJCAI · 学习自适应邻接矩阵，用膨胀因果卷积处理较长的历史序列。 |
| 2019 | [ST-MetaNet](https://doi.org/10.1145/3292500.3330884) | 交通预测 | Meta-Learning, STGNN, Adaptive Graph | [代码](https://github.com/panzheyi/ST-MetaNet) | KDD · 利用地理属性生成因地点而异的模型参数，刻画交通模式的空间差异。 |
| 2020 | [AGCRN](https://arxiv.org/abs/2007.02842) | 交通流量预测 | Graph Convolution, Adaptive Graph | [代码](https://github.com/LeiBAI/AGCRN) | NeurIPS · 通过节点嵌入同时学习图结构与各节点的模型参数。 |
| 2020 | [GMAN](https://arxiv.org/abs/1911.08415) | 交通预测 | Transformer | [代码](https://github.com/zhengchuanpan/GMAN) | AAAI · 用转换注意力直接连接历史观测与未来时间步，减少多步预测的误差累积。 |
| 2022 | [STEP](https://arxiv.org/pdf/2206.09113.pdf) | 交通预测 | Self-Supervised, Transformer, STGNN | [代码](https://github.com/GestaltCogTeam/STEP) | KDD · 先用掩码任务预训练时序编码器，再为预测图网络提供长期上下文。 |
| 2023 | [STAEformer](https://doi.org/10.1145/3583780.3615160) | 交通预测 | Transformer | [代码](https://github.com/XDZhelheim/STAEformer) | CIKM · 通过速度与流量基准评估时空自适应嵌入对标准 Transformer 的影响。 |
| 2024 | [UniST](https://arxiv.org/abs/2402.11838) | 城市时空预测 | Foundation Model | [代码](https://github.com/tsinghua-fib-lab/UniST) | KDD · 通过提示将城市时空模型迁移到数据有限的新城市与新任务。 |
| 2021 | [STFGNN](https://arxiv.org/abs/2012.09641) | 交通流量预测 | STGNN | [代码](https://github.com/MengzhangLI/STFGNN) | AAAI · 在同一层融合多种时空相似性图。 |
| 2020 | [STSGCN](https://ojs.aaai.org/index.php/AAAI/article/view/5438) | 交通流量预测 | Graph Convolution | [代码](https://github.com/Davidham3/STSGCN) | AAAI · 在同一模块中建模相邻时间步的空间与时间相关性。 |
| 2015 | [ConvLSTM](https://doi.org/10.48550/arxiv.1506.04214) | 临近预报 | RNN / LSTM | — | NeurIPS · 提出 ConvLSTM 单元，用卷积保留网格序列中的空间结构，后续用于城市时空预测。 |
| 2015 | [Traffic Flow Prediction With Big Data](https://doi.org/10.1109/tits.2014.2345663) | 交通流量预测 | Autoencoder | — | TITS · 用堆叠自编码器学习交通流特征，并与传统预测方法比较。 |

<!-- END AUTO CURATED DIGEST TABLE -->

### 近期进展

选自库中最近两个年份，每年最多列出三篇有双语解读的论文，优先展示提供代码的工作。

<!-- START AUTO HIGHLIGHTS -->

- **2026** · [6G-conditioned STGNN](https://doi.org/10.1038/s41598-025-32795-0) — 融合网络条件信息的时空建模
- **2026** · [Attention-Weighted VMD-LSSVM](https://doi.org/10.1049/itr2.70144) — 带注意力加权的传统混合模型
- **2026** · [AD-STGCN](https://doi.org/10.1016/j.neunet.2025.108529) — 自适应动态图时空卷积
- **2025** · [Contrastive Pre-training](https://arxiv.org/abs/2503.14980) — 强调跨道路泛化能力
- **2025** · [BiST-IF](https://doi.org/10.1016/j.eswa.2024.125679) — 处理 OD 数据延迟
- **2025** · [MR-UPF](https://doi.org/10.1016/j.neunet.2024.106900) — 多尺度区域辅助任务

<!-- END AUTO HIGHLIGHTS -->

### 全部论文（按年）

全年份目录包含综述、统计方法和相关研究。期刊论文优先采用正式卷期年份。

<!-- START AUTO RECENT PAPERS -->

#### 2015

1. [NeurIPS 2015] Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting [[paper]](https://doi.org/10.48550/arxiv.1506.04214)
2. [TITS 2015] Traffic Flow Prediction With Big Data: A Deep Learning Approach [[paper]](https://doi.org/10.1109/tits.2014.2345663)

#### 2016

1. [SIGSPATIAL 2016] DNN-Based Prediction Model for Spatio-Temporal Data [[paper]](https://doi.org/10.1145/2996913.2997016)

#### 2017

1. [AAAI 2017] Deep Spatio-Temporal Residual Networks for Citywide Crowd Flows Prediction [[paper]](https://arxiv.org/pdf/1610.00081.pdf) [[code-not-official]](https://github.com/topazape/ST-ResNet)
2. [ISPRS IJGI 2017] Road2Vec: Measuring Traffic Interactions in Urban Road System from Massive Travel Routes [[paper]](https://doi.org/10.3390/ijgi6110321)
3. [arXiv 2017] DeepTransport: Learning Spatial-Temporal Dependency for Traffic Condition Forecasting [[paper]](https://arxiv.org/pdf/1709.09585.pdf)

#### 2018

1. [ICLR 2018] Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting [[paper]](https://arxiv.org/abs/1707.01926) [[code-official-tf]](https://github.com/liyaguang/DCRNN) [[code-pytorch]](https://github.com/xlwang233/pytorch-DCRNN) [[data]](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX?usp=drive_open)
2. [IJCAI 2018] Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting [[paper]](https://doi.org/10.24963/ijcai.2018/505) [[code]](https://github.com/VeritasYin/STGCN_IJCAI-18)
3. [AAAI 2018] Deep Multi-View Spatial-Temporal Network for Taxi Demand Prediction [[paper]](https://doi.org/10.1609/aaai.v32i1.11836) [[code]](https://github.com/huaxiuyao/DMVST-Net) [[data]](https://outreach.didichuxing.com/appEn-vue/Personal)
4. [IJCAI 2018] GeoMAN: Multi-level Attention Networks for Geo-sensory Time Series Prediction [[paper]](https://doi.org/10.24963/ijcai.2018/476)
5. [KDD 2018] Hetero-ConvLSTM: A Deep Learning Approach to Traffic Accident Prediction on Heterogeneous Spatio-Temporal Data [[paper]](https://doi.org/10.1145/3219819.3219922)
6. [IJCAI 2018] LC-RNN: A Deep Learning Model for Traffic Speed Prediction [[paper]](https://doi.org/10.24963/ijcai.2018/482)
7. [TITS 2018] Missing Value Imputation for Traffic-Related Time Series Data Based on a Multi-View Learning Method [[paper]](https://doi.org/10.1109/tits.2018.2869768)
8. [TITS 2018] Probabilistic Data Fusion for Short-Term Traffic Prediction With Semiparametric Density Ratio Model [[paper]](https://doi.org/10.1109/tits.2018.2866285)
9. [CVPR 2018] Social GAN: Socially Acceptable Trajectories with Generative Adversarial Networks [[paper]](https://arxiv.org/abs/1803.10892) [[code]](https://github.com/agrimgupta92/sgan)
10. [CS224W 2018] Efficient Traffic Forecasting With Graph Embedding [[paper]](http://snap.stanford.edu/class/cs224w-2018/reports/CS224W-2018-42.pdf) [[code]](https://github.com/syin3/cs224w-traffic)

#### 2019

1. [AAAI 2019] Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting [[paper]](https://doi.org/10.1609/aaai.v33i01.3301922) [[code]](https://github.com/guoshnBJTU/ASTGCN-2019-pytorch)
2. [IJCAI 2019] Graph WaveNet for Deep Spatial-Temporal Graph Modeling [[paper]](https://doi.org/10.24963/ijcai.2019/264) [[code]](https://github.com/nnzhan/Graph-WaveNet)
3. [KDD 2019] Urban Traffic Prediction from Spatio-Temporal Data Using Deep Meta Learning [[paper]](https://doi.org/10.1145/3292500.3330884) [[code]](https://github.com/panzheyi/ST-MetaNet)
4. [TR-C 2019] A generalized Bayesian traffic model [[paper]](https://doi.org/10.1016/j.trc.2019.09.011)
5. [ICLR 2019] Context-aware Forecasting for Multivariate Stationary Time-series [[paper]](https://openreview.net/pdf?id=B1xHUiC5tm)
6. [TITS 2019] Contextualized Spatial–Temporal Network for Taxi Origin-Destination Demand Prediction [[paper]](https://doi.org/10.1109/tits.2019.2915525) [[code]](https://github.com/liulingbo918/CSTN)
7. [TITS 2019] Deep Spatial-Temporal 3D Convolutional Neural Networks for Traffic Data Forecasting [[paper]](https://doi.org/10.1109/tits.2019.2906365)
8. [AAAI 2019] DeepSTN+: Context-aware Spatial-Temporal Neural Network for Crowd Flow Prediction in Metropolis [[paper]](https://doi.org/10.1609/aaai.v33i01.33011020) [[code]](https://github.com/vonfeng/DeepSTN)
9. [TKDE 2019] Flow prediction in spatio-temporal networks based on multitask deep learning [[paper]](https://doi.org/10.1109/tkde.2019.2891537)
10. [IJCAI 2019] GSTNet: Global Spatial-Temporal Network for Traffic Flow Prediction [[paper]](https://doi.org/10.24963/ijcai.2019/317)
11. [WWW 2019] Learning from Multiple Cities: A Meta-Learning Approach for Spatial-Temporal Prediction [[paper]](https://doi.org/10.1145/3308558.3313577)
12. [CIKM 2019] Matrix Factorization for Spatio-Temporal Neural Networks with Applications to Urban Flow Prediction [[paper]](https://doi.org/10.1145/3357384.3357832)
13. [AAAI 2019] Multi-Range Attentive Bicomponent Graph Convolutional NetworkforTraicForecasting [[paper]](https://arxiv.org/abs/1911.12093)
14. [AAAI 2019] Revisiting Spatial-Temporal Similarity: A Deep Learning Framework for Traffic Prediction [[paper]](https://arxiv.org/pdf/1803.01254v2.pdf) [[code]](https://github.com/tangxianfeng/STDN)
15. [ICCV 2019] STGAT: Modeling Spatial-Temporal Interactions for Human Trajectory Prediction [[paper]](https://doi.org/10.1109/iccv.2019.00637) [[code]](https://github.com/huang-xx/STGAT)
16. [TITS 2019] T-GCN: A Temporal Graph Convolutional Network for Traffic Prediction [[paper]](https://arxiv.org/pdf/1811.05320v3.pdf) [[code]](https://github.com/lehaifeng/T-GCN)
17. [TITS 2019] TrafficGAN: Network-Scale Deep Traffic Prediction With Generative Adversarial Nets [[paper]](https://doi.org/10.1109/tits.2019.2955794)
18. [Access 2019] Spatial-Temporal Graph Attention Networks: A Deep Learning Approach for Traffic Forecasting [[paper]](https://doi.org/10.1109/access.2019.2953888)
19. [IJGIS 2019] Traffic speed prediction for intelligent transportation system based on a deep feature fusion model [[paper]](https://doi.org/10.1080/15472450.2019.1583965)
20. [arXiv 2019] Forecaster: A graph transformer for forecasting spatial and time dependent data [[paper]](https://arxiv.org/abs/1909.04019)
21. [IWPHM 2019] Spatio-Temporal Clustering of Traffic Data with Deep Embedded Clustering [[paper]](https://doi.org/10.1145/3356995.3364537)
22. [arXiv 2019] Temporal fusion transformers for interpretable multi-horizon time series forecasting [[paper]](https://arxiv.org/abs/1912.09363)

#### 2020

1. [NeurIPS 2020] Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting [[paper]](https://arxiv.org/abs/2007.02842) [[code]](https://github.com/LeiBAI/AGCRN)
2. [AAAI 2020] GMAN: A Graph Multi-Attention Network for Traffic Prediction [[paper]](https://arxiv.org/abs/1911.08415) [[code]](https://github.com/zhengchuanpan/GMAN)
3. [AAAI 2020] Spatial-Temporal Synchronous Graph Convolutional Networks: A New Framework for Spatial-Temporal Network Data Forecasting [[paper]](https://ojs.aaai.org/index.php/AAAI/article/view/5438) [[code]](https://github.com/Davidham3/STSGCN)
4. [KDD 2020] ConSTGAT: Contextual Spatial-Temporal Graph Attention Network for Travel Time Estimation at Baidu Maps [[paper]](https://www.kdd.org/kdd2020/accepted-papers/view/constgat-contextual-spatial-temporal-graph-attention-network-for-travel-tim)
5. [AAAI 2020] Learning Geo-Contextual Embeddings for Commuting Flow Prediction [[paper]](https://ojs.aaai.org//index.php/AAAI/article/view/5425)
6. [KDD 2020] Preserving Dynamic Attention for Long-Term Spatial-Temporal Prediction [[paper]](https://arxiv.org/abs/2006.08849)
7. [AAAI 2020] Spatio-Temporal Graph Structure Learning for Traffic Forecasting [[paper]](https://ojs.aaai.org//index.php/AAAI/article/view/5470)
8. [TITS 2020] Traffic Flow Imputation Using Parallel Data and Generative Adversarial Networks [[paper]](https://ieeexplore.ieee.org/document/8699108)
9. [WWW 2020] Traffic Flow Prediction via Spatial Temporal Graph Neural Network [[paper]](https://dl.acm.org/doi/abs/10.1145/3366423.3380186)
10. [TITS 2020] Traffic Graph Convolutional Recurrent Neural Network: A Deep Learning Framework for Network-Scale Traffic Learning and Forecasting [[paper]](https://ieeexplore.ieee.org/document/8917706) [[code]](https://github.com/zhiyongc/Graph_Convolutional_LSTM)
11. [ICDM 2020] TSSRGCN: Temporal Spectral Spatial Retrieval Graph Convolutional Network for Traffic Flow Forecasting [[paper]](https://ieeexplore.ieee.org/document/9338393)
12. [Information Fusion 2020] Urban flow prediction from spatiotemporal data using machine learning: A survey [[paper]](https://www.sciencedirect.com/science/article/pii/S1566253519303094)
13. [WWW 2020] What is the Human Mobility in a New City: Transfer Mobility Knowledge Across Cities [[paper]](http://urban-computing.com/pdf/www1208tianfu.pdf)
14. [Information Sciences 2020] Spatial Temporal Incidence Dynamic Graph Neural Networks for Traffic Flow Forecasting [[paper]](https://www.sciencedirect.com/science/article/abs/pii/S0020025520300451?via%3Dihub)
15. [Access 2020] STGAT: Spatial-Temporal Graph Attention Networks for Traffic Flow Forecasting [[paper]](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9146162)
16. [TGIS 2020] Traffic transformer: Capturing the continuity and periodicity of time series for traffic forecasting [[paper]](https://onlinelibrary.wiley.com/doi/abs/10.1111/tgis.12644)
17. [Sensors 2020] City-Wide Traffic Flow Forecasting Using a Deep Convolutional Neural Network [[paper]](https://www.mdpi.com/1424-8220/20/2/421)
18. [ICTON 2020] Traffic Prediction in Optical Networks Using Graph Convolutional Generative Adversarial Networks [[paper]](https://ieeexplore.ieee.org/document/9203477)
19. [arXiv 2020] Bayesian Spatio-Temporal Graph Convolutional Network for Traffic Forecasting [[paper]](https://www.researchgate.net/publication/344678512_Bayesian_Spatio-Temporal_Graph_Convolutional_Network_for_Traffic_Forecasting)
20. [arXiv 2020] Deep Learning on Traffic Prediction: Methods, Analysis and Future Directions [[paper]](https://arxiv.org/abs/2004.08555)
21. [arXiv 2020] Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting [[paper]](https://arxiv.org/pdf/2012.07436.pdf) [[code]](https://github.com/zhouhaoyi/Informer2020)
22. [arXiv 2020] Spatial-Temporal Transformer Networks for Traffic Flow Forecasting [[paper]](https://arxiv.org/abs/2001.02908) [[code-not-official]](https://github.com/wubin5/STTN)
23. [arXiv 2020] ST-GRAT: A Novel Spatio-temporal Graph Attention Network for Accurately Forecasting Dynamically Changing Road Speed [[paper]](https://arxiv.org/abs/1911.13181)
24. [arXiv 2020] Transfer Learning with Graph Neural Networks for Short-Term Highway Traffic Forecasting [[paper]](https://arxiv.org/abs/2004.08038) [[code]](https://github.com/tanwimallick/TL-DCRNN)

#### 2021

1. [AAAI 2021] Spatial-Temporal Fusion Graph Neural Networks for Traffic Flow Forecasting [[paper]](https://arxiv.org/abs/2012.09641) [[code]](https://github.com/MengzhangLI/STFGNN)
2. [TITS 2021] A Spatial-Temporal Attention Approach for Traffic Prediction [[paper]](https://www.researchgate.net/publication/340567373_A_Spatial-Temporal_Attention_Approach_for_Traffic_Prediction)
3. [KDD 2021] Discrete-time Temporal Network Embedding via Implicit Hierarchical Learning in Hyperbolic Space [[paper]](https://doi.org/10.1145/3447548.3467422)
4. [KDD 2021] Dynamic and Multi-faceted Spatio-temporal Deep Learning for Traffic Speed Forecasting [[paper]](https://dl.acm.org/doi/abs/10.1145/3447548.3467275)
5. [TITS 2021] Temporal Multi-Graph Convolutional Network for Traffic Flow Prediction [[paper]](https://ieeexplore.ieee.org/document/9098104)
6. [Mobile Computing 2021] BuildSenSys: Reusing Building Sensing Data for Traffic Prediction with Cross-domain Learning [[paper]](https://ieeexplore.ieee.org/abstract/document/9018140)
7. [Transportmetrica B 2021] Graph attention temporal convolutional network for traffic speed forecasting on road networks [[paper]](https://www.tandfonline.com/doi/abs/10.1080/21680566.2020.1822765?journalCode=ttrb20)
8. [IET ITS 2021] Spatial‐temporal attention wavenet: A deep learning framework for traffic prediction considering spatial‐temporal dependencies [[paper]](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/itr2.12044)
9. [PAKDD 2021] SST-GNN: Simplified Spatio-temporal Traffic forecasting model using Graph Neural Network [[paper]](https://arxiv.org/abs/2104.00055)
10. [IJCNN 2021] Unified Spatio-Temporal Modeling for Traffic Forecasting using Graph Neural Network [[paper]](https://arxiv.org/abs/2104.12518)
11. [arXiv 2021] Graph Neural Network for Traffic Forecasting: A Survey [[paper]](https://arxiv.org/abs/2101.11174)
12. [arXiv 2021] Spatio-temporal joint graph convolutional networks for traffic forecasting [[paper]](https://arxiv.org/abs/2111.13684)
13. [arXiv 2021] Time Series is a Special Sequence: Forecasting with Sample Convolution and Interaction [[paper]](https://arxiv.org/pdf/2106.09305v2.pdf) [[code]](https://github.com/cure-lab/SCINet)

#### 2022

1. [KDD 2022] Pre-training Enhanced Spatial-temporal Graph Neural Network [[paper]](https://arxiv.org/pdf/2206.09113.pdf) [[code]](https://github.com/GestaltCogTeam/STEP)
2. [TITS 2022] 2F-TP:Learning Flexible Spatiotemporal Dependency for Flexible Traffic Prediction [[paper]](https://doi.org/10.1109/tits.2022.3146899)
3. [TR-C 2022] A Deep Learning Approach for Network-wide Dynamic Traffic Prediction during Hurricane Evacuation [[paper]](https://doi.org/10.1016/j.trc.2023.104126)
4. [TKDE 2022] A Graph and Attentive Multi-Path Convolutional Network for Traffic Prediction [[paper]](http://arxiv.org/abs/2205.15218v1)
5. [TKDE 2022] A Lightweight and Accurate Spatial-Temporal Transformer for Traffic Forecasting [[paper]](https://arxiv.org/pdf/2201.00008.pdf)
6. [TITS 2022] Automated Dilated Spatio-Temporal Synchronous Graph Modeling for Traffic Prediction [[paper]](http://arxiv.org/abs/2207.10830v1)
7. [TKDE 2022] Deep Learning for Spatio-Temporal Data Mining: A Survey [[paper]](https://doi.org/10.1109/TKDE.2020.3025580)
8. [CIKM 2022] Enhancing the Robustness via Adversarial Learning and Joint Spatial-Temporal Embeddings in Traffic Forecasting [[paper]](https://doi.org/10.1145/3583780.3614868)
9. [TITS 2022] Exploring Human Mobility for Multi-Pattern Passenger Prediction: A Graph Learning Framework [[paper]](http://arxiv.org/abs/2202.10339v1)
10. [TITS 2022] Few-Sample Traffic Prediction with Graph Networks using Locale as Relational Inductive Biases [[paper]](http://arxiv.org/abs/2203.03965v2)
11. [Information Fusion 2022] Multi-Spatio-temporal Fusion Graph Recurrent Network for Traffic forecasting [[paper]](http://arxiv.org/abs/2205.01480v2)
12. [TITS 2022] PGCN: Progressive Graph Convolutional Networks for Spatial-Temporal Traffic Forecasting [[paper]](http://arxiv.org/abs/2202.08982v3)
13. [TKDE 2022] Spatio-Temporal Meta Learning for Urban Traffic Prediction [[paper]](https://ieeexplore.ieee.org/document/9096591)
14. [AAAI 2022] Spatio-Temporal Meta-Graph Learning for Traffic Forecasting [[paper]](https://doi.org/10.1609/aaai.v37i7.25976)
15. [AAAI 2022] Spatio-Temporal Self-Supervised Learning for Traffic Flow Prediction [[paper]](https://doi.org/10.1609/aaai.v37i4.25555)
16. [AAAI 2022] TS2Vec: Towards Universal Representation of Time Series [[paper]](https://www.aaai.org/AAAI22Papers/AAAI-8809.YueZ.pdf)
17. [ICDE 2022] Uncertainty Quantification for Traffic Forecasting: A Unified Approach [[paper]](https://doi.org/10.1109/icde55515.2023.00081)
18. [Neural Networks 2022] A Graph-based U-Net Model for Predicting Traffic in unseen Cities [[paper]](http://arxiv.org/abs/2202.06725v4)
19. [DMKD 2022] Graph Convolutional Networks for Traffic Forecasting with Missing Values [[paper]](http://arxiv.org/abs/2212.06419v1)
20. [SSCI 2022] Simpler is better: Multilevel Abstraction with Graph Convolutional Recurrent Neural Network Cells for Traffic Prediction [[paper]](http://arxiv.org/abs/2209.03858v1)
21. [CCIS 2022] Spatial-Temporal Adaptive Graph Convolution with Attention Network for Traffic Forecasting [[paper]](https://doi.org/10.1007/978-981-19-8915-5_8)
22. [Applied Intelligence 2022] Spatial-temporal graph neural network for traffic forecasting: An overview and open research issues [[paper]](https://doi.org/10.1007/s10489-021-02587-w)
23. [Neural Networks 2022] Spatio-Temporal Latent Graph Structure Learning for Traffic Forecasting [[paper]](https://doi.org/10.1109/ijcnn55064.2022.9892191)
24. [LNCS 2022] STLGRU: Spatio-Temporal Lightweight Graph GRU for Traffic Flow Prediction [[paper]](https://doi.org/10.1007/978-981-97-2266-2_23)
25. [arXiv 2022] A spatial-temporal short-term traffic flow prediction model based on dynamical-learning graph convolution mechanism [[paper]](http://arxiv.org/abs/2205.04762v1)
26. [arXiv 2022] Accurate non-stationary short-term traffic flow prediction method [[paper]](http://arxiv.org/abs/2205.00517v1)
27. [arXiv 2022] Adaptive Graph Spatial-Temporal Transformer Network for Traffic Flow Forecasting [[paper]](http://arxiv.org/abs/2207.05064v1)
28. [arXiv 2022] Deep-Ensemble-Based Uncertainty Quantification in Spatiotemporal Graph Neural Networks for Traffic Forecasting [[paper]](http://arxiv.org/abs/2204.01618v2)
29. [arXiv 2022] Domain Adversarial Spatial-Temporal Network: A Transferable Framework for Short-term Traffic Forecasting across Cities [[paper]](http://arxiv.org/abs/2202.03630v2)
30. [arXiv 2022] Efficient Traffic State Forecasting using Spatio-Temporal Network Dependencies: A Sparse Graph Neural Network Approach [[paper]](http://arxiv.org/abs/2211.03033v1)
31. [arXiv 2022] Explainable Graph Pyramid Autoformer for Long-Term Traffic Forecasting [[paper]](http://arxiv.org/abs/2209.13123v1)
32. [arXiv 2022] Hierarchical Graph Pooling is an Effective Citywide Traffic Condition Prediction Model [[paper]](http://arxiv.org/abs/2209.03629v1)
33. [arXiv 2022] Hierarchical Graph Structures for Congestion and ETA Prediction [[paper]](http://arxiv.org/abs/2211.11762v1)
34. [arXiv 2022] Learning spatiotemporal features from incomplete data for traffic flow prediction using hybrid deep neural networks [[paper]](http://arxiv.org/abs/2204.10222v1)
35. [arXiv 2022] NodeTrans: A Graph Transfer Learning Approach for Traffic Prediction [[paper]](http://arxiv.org/abs/2207.01301v1)
36. [arXiv 2022] Spatial-Temporal Graph Convolutional Gated Recurrent Network for Traffic Forecasting [[paper]](http://arxiv.org/abs/2210.02737v1)
37. [arXiv 2022] Spatial-Temporal Interactive Dynamic Graph Convolution Network for Traffic Forecasting [[paper]](http://arxiv.org/abs/2205.08689v5)
38. [arXiv 2022] STCGAT: A Spatio-temporal Causal Graph Attention Network for traffic flow prediction in Intelligent Transportation Systems [[paper]](http://arxiv.org/abs/2203.10749v3)
39. [arXiv 2022] STGC-GNNs: A GNN-based traffic prediction framework with a spatial-temporal Granger causality graph [[paper]](https://doi.org/10.2139/ssrn.4378318)
40. [arXiv 2022] SwinUNet3D -- A Hierarchical Architecture for Deep Traffic Prediction using Shifted Window Transformers [[paper]](http://arxiv.org/abs/2201.06390v1)
41. [arXiv 2022] Towards Spatio-Temporal Cross-Platform Graph Embedding Fusion for Urban Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2208.06947v2)
42. [arXiv 2022] Traffic-Twitter Transformer: A Nature Language Processing-joined Framework For Network-wide Traffic Forecasting [[paper]](http://arxiv.org/abs/2206.11078v3)

#### 2023

1. [CIKM 2023] Spatio-Temporal Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting [[paper]](https://doi.org/10.1145/3583780.3615160) [[code]](https://github.com/XDZhelheim/STAEformer)
2. [CIKM 2023] Cross-city Few-Shot Traffic Forecasting via Traffic Pattern Bank [[paper]](http://arxiv.org/abs/2308.09727v1)
3. [ICDE 2023] Dynamic Hypergraph Structure Learning for Traffic Flow Forecasting [[paper]](https://arxiv.org/abs/2309.12028)
4. [CIKM 2023] Mask- and Contrast-Enhanced Spatio-Temporal Learning for Urban Flow Prediction [[paper]](https://doi.org/10.1145/3583780.3614958) [[code]](https://github.com/CodeZx6/MCSTL)
5. [WSDM 2023] MultiSPANS: A Multi-range Spatial-Temporal Transformer Network for Traffic Forecast via Structural Entropy Optimization [[paper]](http://arxiv.org/abs/2311.02880v1)
6. [CIKM 2023] Rethinking Sensors Modeling: Hierarchical Information Enhanced Traffic Forecasting [[paper]](http://arxiv.org/abs/2309.11284v1)
7. [CIKM 2023] Revealing the Power of Masked Autoencoders in Traffic Forecasting [[paper]](http://arxiv.org/abs/2309.15169v2)
8. [CIKM 2023] Spatio-Temporal Meta Contrastive Learning [[paper]](http://arxiv.org/abs/2310.17678v1)
9. [Information Sciences 2023] Adaptive Dependency Learning Graph Neural Networks [[paper]](http://arxiv.org/abs/2312.03903v1)
10. [TKDD 2023] Dynamic Graph Convolutional Recurrent Network for Traffic Prediction: Benchmark and Solution [[paper]](https://dl.acm.org/doi/10.1145/3532611) [[code]](https://github.com/tsinghua-fib-lab/Traffic-Benchmark)
11. [ISC2 2023] Improving Traffic Density Forecasting in Intelligent Transportation Systems Using Gated Graph Neural Networks [[paper]](http://arxiv.org/abs/2310.17729v1)
12. [Transportation Research Record 2023] Networkwide Traffic State Forecasting Using Exogenous Information: A Multi-Dimensional Graph Attention-Based Approach [[paper]](http://arxiv.org/abs/2310.12353v1)
13. [Chaos 2023] SAMSGL: Series-Aligned Multi-Scale Graph Learning for Spatio-Temporal Forecasting [[paper]](https://doi.org/10.1063/5.0211403)
14. [Knowledge-Based Systems 2023] Spatio-temporal fusion and contrastive learning for urban flow prediction [[paper]](https://doi.org/10.1016/j.knosys.2023.111104) [[code]](https://github.com/CodeZx6/ST-CSL)
15. [arXiv 2023] Adaptive Graph Convolution Networks for Traffic Flow Forecasting [[paper]](https://arxiv.org/abs/2307.05517) [[code]](https://github.com/zhengdaoli/AGC-net)
16. [arXiv 2023] Distil the informative essence of loop detector data set: Is network-level traffic forecasting hungry for more data? [[paper]](http://arxiv.org/abs/2310.20366v1)
17. [arXiv 2023] Irregular Traffic Time Series Forecasting Based on Asynchronous Spatio-Temporal Graph Convolutional Network [[paper]](http://arxiv.org/abs/2308.16818v3)
18. [arXiv 2023] Meta Attentive Graph Convolutional Recurrent Network for Traffic Forecasting [[paper]](http://arxiv.org/abs/2308.14377v1)
19. [arXiv 2023] Spatial-Temporal Hypergraph Neural Network for Traffic Forecasting [[paper]](http://arxiv.org/abs/2310.16070v1)
20. [arXiv 2023] ST-MLP: A Cascaded Spatio-Temporal Linear Framework with Channel-Independence Strategy for Traffic Forecasting [[paper]](http://arxiv.org/abs/2308.07496v1)
21. [arXiv 2023] Test-Time Compensated Representation Learning for Extreme Traffic Forecasting [[paper]](http://arxiv.org/abs/2309.09074v1)

#### 2024

1. [KDD 2024] UniST: A Prompt-Empowered Universal Model for Urban Spatio-Temporal Prediction [[paper]](https://arxiv.org/abs/2402.11838) [[code]](https://github.com/tsinghua-fib-lab/UniST)
2. [Information Fusion 2024] COOL: A Conjoint Perspective on Spatio-Temporal Graph Neural Network for Traffic Forecasting [[paper]](https://arxiv.org/abs/2403.01091)
3. [Advanced Engineering Informatics 2024] Multimodal joint prediction of traffic spatial-temporal data with graph sparse attention mechanism and bidirectional temporal convolutional network [[paper]](http://arxiv.org/abs/2412.19842v1)
4. [ISPRS IJGI 2024] Traffic Flow Prediction Based on Federated Learning and Spatio-Temporal Graph Neural Networks [[paper]](https://doi.org/10.3390/ijgi13060210)
5. [Systems 2024] Generalized spatial–temporal regression graph convolutional transformer for traffic forecasting [[paper]](https://doi.org/10.1007/s40747-024-01578-x)
6. [Systems 2024] LSTTN: A Long-Short Term Transformer-based Spatio-temporal Neural Network for Traffic Flow Forecasting [[paper]](https://doi.org/10.1016/j.knosys.2024.111637)
7. [Array 2024] Predicting Traffic Flow with Federated Learning and Graph Neural with Asynchronous Computations Network [[paper]](http://arxiv.org/abs/2401.02723v2)
8. [arXiv 2024] A novel hybrid time-varying graph neural network for traffic flow forecasting [[paper]](http://arxiv.org/abs/2401.10155v4)
9. [arXiv 2024] Deep Multi-View Channel-Wise Spatio-Temporal Network for Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2404.15034v1)
10. [arXiv 2024] Enhanced Traffic Flow Prediction with Multi-Segment Fusion Tensor Graph Convolutional Networks [[paper]](http://arxiv.org/abs/2408.04232v1)
11. [arXiv 2024] Global-Aware Enhanced Spatial-Temporal Graph Recurrent Networks: A New Framework For Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2401.04135v1)
12. [arXiv 2024] ST-Mamba: Spatial-Temporal Selective State Space Model for Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2404.13257v2)

#### 2025

1. [Information Fusion 2025] A Cloud-Based Spatio-Temporal GNN-Transformer Hybrid Model for Traffic Flow Forecasting with External Feature Integration [[paper]](http://arxiv.org/abs/2510.27039v1)
2. [AAAI 2025] Efficient Traffic Prediction Through Spatio-Temporal Distillation [[paper]](http://arxiv.org/abs/2501.10459v2)
3. [Ain Shams Engineering Journal 2025] A Multi-Layer CNN-GRUSKIP model based on transformer for spatial TEMPORAL traffic flow prediction [[paper]](http://arxiv.org/abs/2501.07593v1)
4. [ESWA 2025] Enhancing origin–destination flow prediction via bi-directional spatio-temporal inference and interconnected feature evolution [[paper]](https://doi.org/10.1016/j.eswa.2024.125679) [[code]](https://github.com/CodeZx6/BiST-IF)
5. [Neural Networks 2025] Enhancing urban flow prediction via mutual reinforcement with multi-scale regional information [[paper]](https://doi.org/10.1016/j.neunet.2024.106900) [[code]](https://github.com/CodeZx6/MR-UPF)
6. [ICASSP 2025] SFADNet: Spatio-temporal Fused Graph based on Attention Decoupling Network for Traffic Prediction [[paper]](http://arxiv.org/abs/2501.04060v1)
7. [Neural Computing and Applications 2025] Short-term multi-step-ahead sector-based traffic flow prediction based on the attention-enhanced graph convolutional LSTM network (AGC-LSTM) [[paper]](https://doi.org/10.1007/s00521-024-09827-3)
8. [Sensors 2025] An Adaptive Spatio-Temporal Traffic Flow Prediction Using Self-Attention and Multi-Graph Networks [[paper]](https://doi.org/10.3390/s25010282)
9. [arXiv 2025] Embedding spatial context in urban traffic forecasting with contrastive pre-training [[paper]](https://arxiv.org/abs/2503.14980) [[code]](https://github.com/mattchrlw/forecasting-on-new-roads)
10. [arXiv 2025] FasterSTS: A Faster Spatio-Temporal Synchronous Graph Convolutional Networks for Traffic flow Forecasting [[paper]](http://arxiv.org/abs/2501.00756v1)
11. [arXiv 2025] FlowDistill: Scalable Traffic Flow Prediction via Distillation from LLMs [[paper]](http://arxiv.org/abs/2504.02094v1)
12. [arXiv 2025] GraphSparseNet: a Novel Method for Large Scale Traffic Flow Prediction [[paper]](https://arxiv.org/abs/2502.19823)
13. [arXiv 2025] MSCMHMST: A traffic flow prediction model based on Transformer [[paper]](http://arxiv.org/abs/2503.13540v1)
14. [arXiv 2025] PPTNet: A Hybrid Periodic Pattern-Transformer Architecture for Traffic Flow Prediction and Congestion Identification [[paper]](http://arxiv.org/abs/2505.13047v2)

#### 2026

1. [AAAI 2026] Meta Dynamic Graph for Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2601.10328v1)
2. [IJCAI 2026] UniST-Pred: A Robust Unified Framework for Spatio-Temporal Traffic Forecasting in Transportation Networks Under Disruptions [[paper]](http://arxiv.org/abs/2602.14049v3)
3. [ICDE 2026] VisiFold: Long-Term Traffic Forecasting via Temporal Folding Graph and Node Visibility [[paper]](http://arxiv.org/abs/2603.11816v1)
4. [Scientific Reports 2026] 6G conditioned spatiotemporal graph neural networks for real time traffic flow prediction [[paper]](https://doi.org/10.1038/s41598-025-32795-0)
5. [IET ITS 2026] A Novel Attention-Weighted VMD-LSSVM Model for High-Accuracy Short-Term Traffic Prediction [[paper]](https://doi.org/10.1049/itr2.70144)
6. [Neural Networks 2026] Adaptive dynamic spatial-temporal graph convolutional neural network for traffic flow prediction [[paper]](https://doi.org/10.1016/j.neunet.2025.108529)
7. [ESWA 2026] Exploiting dynamic spatio-temporal correlations for origin-destination demand prediction [[paper]](https://doi.org/10.1016/j.eswa.2025.130095)
8. [PLoS ONE 2026] Feature-enhanced iTransformer: A two-stage framework for high-accuracy long-horizon traffic flow forecasting [[paper]](https://doi.org/10.1371/journal.pone.0340389)
9. [ESWA 2026] HySRD-Net: Hybrid spectral residual diffusion on spatio-temporal graphs for probabilistic traffic forecasting [[paper]](https://doi.org/10.1016/j.eswa.2026.131214)
10. [IEEE IoT Journal 2026] PIMCST: Physics-Informed Multi-Phase Consensus and Spatio-Temporal Few-Shot Learning for Traffic Flow Forecasting [[paper]](https://doi.org/10.1109/jiot.2026.3700641)
11. [LNCS 2026] STVMamba: A Spatio-Temporal-Variable Modeling Network with Selective State Space Mechanism for Long-Horizon Traffic Forecasting [[paper]](https://doi.org/10.1007/978-981-95-5761-5_18)
12. [Electronics 2026] Dynamic Graph Information Bottleneck for Traffic Prediction [[paper]](https://doi.org/10.3390/electronics15030623)
13. [Electronics 2026] Multi-Scale Graph-Decoupling Spatial-Temporal Network for Traffic Flow Forecasting in Complex Urban Environments [[paper]](https://doi.org/10.3390/electronics15030495)
14. [Systems 2026] PDR-STGCN: An Enhanced STGCN with Multi-Scale Periodic Fusion and a Dynamic Relational Graph for Traffic Forecasting [[paper]](https://doi.org/10.3390/systems14010102)
15. [Electronics 2026] TSAformer: A Traffic Flow Prediction Model Based on Cross-Dimensional Dependency Capture [[paper]](https://doi.org/10.3390/electronics15010231)
16. [arXiv 2026] A Global-Local Graph Attention Network for Traffic Forecasting [[paper]](http://arxiv.org/abs/2605.16726v1)
17. [arXiv 2026] ADMFormer: An Adaptive-Decomposition Transformer with Time-Varying Masked Spatial Attention for Traffic Forecasting [[paper]](http://arxiv.org/abs/2605.25543v1)
18. [arXiv 2026] ButterMamba: Butterworth-Enhanced Spatial-Temporal Mamba for Efficient Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2608.29658v1)
19. [arXiv 2026] EMAGN: Efficient Multi-Attention Graph Network via Learned Clustering for Scalable Traffic Forecasting [[paper]](http://arxiv.org/abs/2607.13241v1)
20. [arXiv 2026] EvoST: Adapting Traffic Forecasters to Evolving Sensor Graphs [[paper]](http://arxiv.org/abs/2607.25875v5)
21. [arXiv 2026] Explaining spatial information flow in short-term traffic forecasting models using a gated graph attention network [[paper]](http://arxiv.org/abs/2609.20217v1)
22. [arXiv 2026] FAST: A Synergistic Framework of Attention and State-space Models for Spatiotemporal Traffic Prediction [[paper]](http://arxiv.org/abs/2604.13453v1)
23. [arXiv 2026] FedLLM: A Privacy-Preserving Federated Large Language Model for Explainable Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2604.16612v1)
24. [arXiv 2026] GAMMA-Net: Adaptive Long-Horizon Traffic Spatio-Temporal Forecasting Model based on Interleaved Graph Attention and Multi-Axis Mamba [[paper]](http://arxiv.org/abs/2604.16859v1)
25. [arXiv 2026] GAS-PFN: Graph-Aware Spatiotemporal Prior-Data Fitted Networks for Zero-Shot Traffic Forecasting [[paper]](http://arxiv.org/abs/2610.37598v1)
26. [arXiv 2026] GEnSHIN: Graphical Enhanced Spatio-temporal Hierarchical Inference Network for Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2601.04550v1)
27. [arXiv 2026] Long-Horizon Traffic Forecasting via Incident-Aware Conformal Spatio-Temporal Transformers [[paper]](http://arxiv.org/abs/2603.16857v1)
28. [arXiv 2026] PatchSTG: Scalable Spatiotemporal Graph Transformers for Traffic Forecasting on Irregular Sensor Networks [[paper]](http://arxiv.org/abs/2606.09872v1)
29. [arXiv 2026] Revisiting the Adversarial Robustness of Graph-Based Traffic Forecasting [[paper]](http://arxiv.org/abs/2607.27604v1)
30. [arXiv 2026] Spectral Adaptive Graph Transformer for Efficient and Scalable Traffic Forecasting [[paper]](http://arxiv.org/abs/2610.25140v1)
31. [arXiv 2026] STMemoLLM: A Spatial-Temporal Memory-Augmented LLM for Robust Traffic Forecasting [[paper]](http://arxiv.org/abs/2611.30148v1)
32. [arXiv 2026] Structure-Guided Spatiotemporal Attention Graph Neural Network for Traffic Flow Prediction [[paper]](http://arxiv.org/abs/2608.14177v1)

<!-- END AUTO RECENT PAPERS -->

## 0x01 教程

### 教材

1. [Urban Computing](https://mitpress.mit.edu/books/urban-computing)
2. [Traffic Flow Dynamics: Data, Models and Simulation](https://link.springer.com/book/10.1007/978-3-642-32460-4)
3. [Transportation Network Analysis](https://link.springer.com/book/10.1007/978-1-4419-6142-6)
4. [Fundamentals of Transportation and Traffic Operations](https://www.elsevier.com/books/fundamentals-of-transportation-and-traffic-operations/garber/978-0-08-102671-7)

### 博客

1. [Traffic prediction with advanced Graph Neural Networks](https://deepmind.com/blog/article/traffic-prediction-with-advanced-graph-neural-networks)
2. [LibCity Documentation (Quick Start)](https://libcity.ai/quick_start.html)
3. [LibCity Tutorials](https://libcity.ai/tutorials.html)
4. [DCRNN Official Repository](https://github.com/liyaguang/DCRNN)
5. [Traffic-Benchmark (KDD 2021)](https://github.com/tsinghua-fib-lab/Traffic-Benchmark)
6. [PyTorch Geometric Temporal Documentation](https://pytorch-geometric-temporal.readthedocs.io/en/latest/)

## 0x02 数据源

### 数据集

<!-- START AUTO DATASETS -->

#### 中国以外地区

- [METR-LA](https://github.com/liyaguang/DCRNN) · [使用说明](datasets/METR.md) — 207 个传感器，每 5 分钟记录一次车速。与 DCRNN 对比时使用作者发布的版本。
- [PEMS-BAY](https://github.com/liyaguang/DCRNN) · [使用说明](datasets/PEMS.md) — 325 个传感器，每 5 分钟记录一次车速。与 DCRNN 对比时使用作者发布的版本。
- [NYC-Bike](https://citibikenyc.com/system-data) · [使用说明](datasets/NYC-Bike.md) — Citi Bike 行程。站点计数与 BikeNYC 网格版本需分开评测。
- [NYC-Taxi](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [使用说明](datasets/NYC-Taxi.md) — TLC 行程。注明车型、分区或网格版本及聚合窗口。
- [PEMS03](https://github.com/Davidham3/STSGCN) — STSGCN 和 STFGNN 实验使用的 358 个传感器的 5 分钟流量。
- [PEMS04](https://github.com/XDZhelheim/STAEformer) — 307 个传感器，5 分钟流量。需与速度基准分开比较。
- [PEMS07](https://github.com/XDZhelheim/STAEformer) — 883 个传感器，5 分钟流量。需与速度基准分开比较。
- [PEMS08](https://github.com/XDZhelheim/STAEformer) — 170 个传感器，5 分钟流量。需与速度基准分开比较。
- [PeMSD7(M)](https://github.com/VeritasYin/STGCN_IJCAI-18) — STGCN 使用的 228 站点车速基准，与 PEMS07 流量数据不同。
- [PeMSD7(L)](https://github.com/VeritasYin/STGCN_IJCAI-18) — STGCN 使用的 1026 站点车速基准，与 PEMS07 流量数据不同。
- [NYC-TOD2018](https://doi.org/10.1016/j.eswa.2025.130095) — 纽约起讫点需求，2018 年版本。
- [NYC-TOD2019](https://doi.org/10.1016/j.eswa.2025.130095) — 纽约起讫点需求，2019 年版本。
- [PEMS-SF (UCI)](https://archive.ics.uci.edu/dataset/204/pems+sf) — 各站点的占有率，与 PEMS-BAY 车速序列不同。
- [Seattle Loop Detector](https://github.com/zhiyongc/Seattle-Loop-Data) — 感应线圈车速与流量。
- [Queensland road data](https://www.data.qld.gov.au/dataset/road-location-and-traffic-data) — 道路位置与交通量。
- [Cityscapes](https://www.cityscapes-dataset.com) — 城市街景理解。
- [Grand Central Station](https://www.ee.cuhk.edu.hk/~xgwang/grandcentral.html) — 火车站行人轨迹。
- [LEHD](https://lehd.ces.census.gov/data/) — 就业与居住地之间的通勤流。
- [PLUTO](https://www.nyc.gov/site/planning/data-maps/open-data/dwn-pluto-mappluto.page) — 土地用途与地块属性。

#### 中国

- [BJER4](https://arxiv.org/abs/1709.04875) — STGCN 使用的北京环路车速数据。
- [TaxiBJ](https://arxiv.org/abs/1610.00081) — 网格出租车流入和流出量。需核对使用的时间段。
- [BJ_FLOW](https://github.com/panzheyi/ST-MetaNet) — ST-MetaNet 发布的北京 32 × 32 网格小时流量。
- [Xiamen](https://arxiv.org/abs/1911.08415) — GMAN 使用的 95 个传感器交通流量。
- [HZMetro](https://github.com/CodeZx6/BiST-IF) — 地铁起讫站需求。
- [ApolloScape](https://github.com/ApolloScapeAuto/dataset-api/tree/master/trajectory_prediction) — 不同光照与交通条件下的图像、激光雷达点云和标注轨迹。
- [DiDi Gaia Initiative](https://outreach.didichuxing.com/) — 路网、道路属性和路况。
- [Baidu Open Data](https://ai.baidu.com/broad/download?dataset=traffic) — 交通流数据。
- [HZJTD](http://www.hzjtydzs.com/index2.html) — 202 条城市道路的速度、交通量与拥堵指数。

<!-- END AUTO DATASETS -->

### ETA

1. [深圳网约车行程轨迹数据-SIGSPATIAL 2021 GISCUP 预估到达时间数据集](https://outreach.didichuxing.com/app-vue/DatasetProjectDetail?id=1028)

### 网站

- [Caltrans PeMS](https://pems.dot.ca.gov/)
- [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration)
- [data.world](https://data.world/datasets/traffic)
- [INRIX](https://datarade.ai/data-providers/inrix/profile) — 付费数据

## 0x03 工具库

<!-- START AUTO TOOLKITS -->

- [LibCity](https://libcity.ai) — 统一平台：60+ 交通预测模型、数据与评测
- [PyTorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/en/latest/) — 基于 PyG 的时空图网络层
- [Traffic-Benchmark](https://github.com/tsinghua-fib-lab/Traffic-Benchmark) — KDD 2021 基准与可复现流水线
- [BasicTS](https://github.com/GestaltCogTeam/BasicTS) — 时序预测标准评测套件
- [OpenSTL](https://github.com/chengtan9907/OpenSTL) — 时空预测学习基准
- [Open Source Routing Machine](http://project-osrm.org) — 路网寻路 / ETA 后端
- [UrbanPy](https://github.com/EL-BID/urbanpy) — 城市数据下载与可达性分析
- [transdim](https://github.com/xinychen/transdim) — 时空插补与预测基线

<!-- END AUTO TOOLKITS -->

## 0x04 会议与期刊

1. ACM SIGSPATIAL SpatialDI
2. [IEEE Transactions on Intelligent Transportation Systems](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6979)
3. [Association for the Advancement of Artificial Intelligence](https://www.aaai.org)

## 0x05 研究团队

### 公司

<!-- START AUTO COMPANIES -->

- [城市计算](http://urban-computing.com/yuzheng)
- [Google DeepMind](https://deepmind.google/)
- [Waymo Research](https://waymo.com/research/)
- [百度 Apollo](https://apollo.auto/)

<!-- END AUTO COMPANIES -->

### 高校

<!-- START AUTO COLLEGES -->

- [北京交通大学 万怀宇老师团队](http://faculty.bjtu.edu.cn/8793/) — 时空数据挖掘、社交网络分析、信息抽取与知识图谱。
- [清华大学 未来智能实验室 (FIB)](https://fi.ee.tsinghua.edu.cn/) — 城市科学、时空建模与大规模 AI 系统。
- [同济大学 ITS 研究中心（杨晓光团队）](https://itscenter.tongji.edu.cn/) — 交通系统工程、交通控制、公共交通系统与智能交通。
- [同济大学 STEP Lab（杜豫川团队）](https://steps.tongji.edu.cn/) — 交通感知、交通基础设施智能化与交通 AI。
- [中南大学 智能测控与信息技术研究所](https://stte.csu.edu.cn/info/1031/5767.htm) — 交通系统感知、诊断与智能协同。
- [中南大学 综合运输智能仿真与决策研究所](https://stte.csu.edu.cn/info/1031/5764.htm) — 交通优化、仿真与数据驱动决策。
- [西南交通大学 复杂交通系统智能设计实验室](https://idctslab.swjtu.edu.cn/) — 复杂交通系统的数据驱动与人工智能方法。
- [加州大学伯克利分校 交通研究所 (ITS)](https://its.berkeley.edu/) — 交通系统分析、智能交通系统、交通运行与出行研究。
- [加州大学伯克利分校 PATH](https://its.berkeley.edu/research-centers/path) — 智能交通、车路协同与自动驾驶相关交通系统研究。
- [麻省理工学院 Senseable City Lab](https://senseable.mit.edu/) — 数据驱动城市计算、出行行为分析与实时城市感知。
- [伦敦大学学院 CASA](https://www.ucl.ac.uk/casa) — 城市分析、时空建模与计算城市科学。
- [新加坡南洋理工大学 TRC](https://www.ntu.edu.sg/trc) — 陆路交通系统、公共交通与数据驱动出行研究。

<!-- END AUTO COLLEGES -->

## 0x06 相关仓库

1. [Hugging Face papers](https://huggingface.co/papers/trending)

2. https://github.com/topics/traffic-prediction

3. [Awesome-Trajectory-Prediction](https://github.com/xuehaouwa/Awesome-Trajectory-Prediction)

4. [traffic_prediction](https://github.com/aprbw/traffic_prediction)

5. [transdim](https://github.com/xinychen/transdim)

   时空数据缺失值填补与预测工具。

6. [城市数据派](https://www.udparty.com/index.php/lists/cases?page=0&keyword=交通)

7. [Multivariate Time Series Forecasting](https://huggingface.co/papers/trending)

8. [deep-learning-time-series](https://github.com/Alro10/deep-learning-time-series)

9. [GNN paper](https://github.com/thunlp/GNNPapers#traffic-network)

10. [Discovering millions of datasets on the web](https://blog.google/products/search/discovering-millions-datasets-web/)

11. [LibCity](https://libcity.ai)
    集成交通预测模型、数据集与评测指标的开源平台。

12. [GNN4Traffic](https://github.com/jwwthu/GNN4Traffic)

13. [交通轨迹数据、工具、论文汇总](https://zhuanlan.zhihu.com/p/119425995)

14. [AGC-net](https://github.com/zhengdaoli/AGC-net)

15. [Forecasting on New Roads](https://github.com/mattchrlw/forecasting-on-new-roads)

## 0x07 基准与评测

1. 任务定义：以短期交通流/速度预测为主，通常以多步预测（15/30/60 分钟）衡量模型的短时与中时性能。
2. 常用数据集：METR-LA、PEMS-BAY 是最常用的公开基准；建议标注时间粒度、采样周期、缺失率和空间覆盖范围。
3. 常用指标：MAE、RMSE、MAPE 为主；建议同时报告不同预测步长的指标，避免只给单一预测步。
4. 训练划分：按时间顺序划分训练/验证/测试，避免随机划分造成信息泄露。
5. 复现实验：建议提供随机种子、硬件信息、训练时长与参数规模，以便结果可复现。

### 基准矩阵

<!-- START AUTO BENCHMARK -->

| 数据集 | 区域 | 预测信号 | 空间单元 | 时间粒度 | 示例步长 | 指标 | 切分 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [METR-LA](datasets/METR.md) | 美国洛杉矶 | 速度 | 207 | 5 分钟 | 15/30/60 分钟 | MAE, RMSE, MAPE | 按时间顺序 |
| [PEMS-BAY](datasets/PEMS.md) | 美国旧金山湾区 | 速度 | 325 | 5 分钟 | 15/30/60 分钟 | MAE, RMSE, MAPE | 按时间顺序 |
| [NYC-Bike](datasets/NYC-Bike.md) | 美国纽约 | 单车需求 | 站点或网格 | 依论文而定 | 30/60 分钟 | MAE, RMSE, MAPE | 依论文而定 |
| [NYC-Taxi](datasets/NYC-Taxi.md) | 美国纽约 | 出租车需求 / OD | 分区或网格 | 依论文而定 | 30/60 分钟 | MAE, RMSE, MAPE | 依论文而定 |

<!-- END AUTO BENCHMARK -->

按 [DCRNN 数据处理脚本](https://github.com/liyaguang/DCRNN/blob/master/scripts/generate_training_data.py)，按时间排序的样本窗口约按 70%、10%、20% 划分为训练、验证和测试集。请记录时间边界和缺失值掩码。纽约行程数据的聚合、预测步长和切分取决于具体研究。

## 0x08 研究趋势

[查看交互趋势图](https://coolgiserz.github.io/Awesome-Traffic-Prediction/zh/trends/)。月度图表使用[待审核候选论文](updates/monthly-paper-candidates.md)。年度图表按论文 ID 去重，仅反映本库收录样本。

最新月度论文标题词云：

![月度论文词云](updates/wordcloud/monthly-paper-wordcloud-latest.png)

最新 Top-K 术语频次图：

![月度Top术语](updates/wordcloud/monthly-paper-wordcloud-topk-latest.png)

按年份热点对比图：

![年度热点趋势](updates/hotspots/yearly-hotspots-trend.png)

按年份主题线图：

![年度主题趋势](updates/hotspots/yearly-theme-trends.png)

## 贡献

贡献方式请参考 [这里](./CONTRIBUTION.md)

<!-- links -->

[forks-shield]: https://img.shields.io/github/forks/Coolgiserz/Awesome-Traffic-Prediction.svg?style=flat-square
[forks-url]: https://github.com/Coolgiserz/Awesome-Traffic-Prediction/network/members
[stars-shield]: https://img.shields.io/github/stars/Coolgiserz/Awesome-Traffic-Prediction.svg?style=flat-square
[stars-url]: https://github.com/Coolgiserz/Awesome-Traffic-Prediction/stargazers
