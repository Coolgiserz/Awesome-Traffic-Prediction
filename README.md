# Awesome Traffic Prediction

Chinese version: [README.zh.md](./README.zh.md)

![Datasets](https://img.shields.io/badge/dataset-v0.4-green) ![Papers](https://img.shields.io/badge/paper-v1.3-orange)
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]

Explore traffic prediction papers, datasets, implementations and evaluation protocols.

[Browse the site](https://coolgiserz.github.io/Awesome-Traffic-Prediction/) · [Search](https://coolgiserz.github.io/Awesome-Traffic-Prediction/search/) · [Paper library](https://coolgiserz.github.io/Awesome-Traffic-Prediction/papers/) · [Research lineage](research-lineage.md)

## Start here

- **New to the field?** Follow the [landmark papers](https://coolgiserz.github.io/Awesome-Traffic-Prediction/landmarks/) from grid models to graph learning and pretraining.
- **Looking for a model?** Search the [paper library](https://coolgiserz.github.io/Awesome-Traffic-Prediction/papers/) by acronym, author, method or dataset.
- **Choosing a dataset?** Compare [sources](#0x02-datasource) and the [benchmark matrix](#benchmark-matrix) by signal, spatial unit and sampling interval.
- **Reproducing a result?** Start with [METR-LA](datasets/METR.md) or [PEMS-BAY](datasets/PEMS.md), check the [benchmark protocol](#0x07-benchmark--evaluation), then run [DCRNN](https://github.com/liyaguang/DCRNN).

<!-- START doctoc generated TOC please keep comment here to allow auto update -->
<!-- DON'T EDIT THIS SECTION, INSTEAD RE-RUN doctoc TO UPDATE -->

- [0x00 Papers](#0x00-papers)
  - [Surveys and related methods](#surveys-and-related-methods)
  - [Landmark and notable papers](#landmark-and-notable-papers)
  - [Recent advances](#recent-advances)
  - [All papers by year](#all-papers-by-year)
- [0x01 Tutorial](#0x01-tutorial)
  - [Textbook](#textbook)
  - [Blogs](#blogs)
- [0x02 DataSource](#0x02-datasource)
  - [Datasets](#datasets)
  - [ETA](#eta)
  - [Website](#website)
- [0x03 Toolkits](#0x03-toolkits)
- [0x04 Conferences & Journals](#0x04-conferences--journals)
- [0x05 Research Group](#0x05-research-group)
  - [Company](#company)
  - [College](#college)
- [0x06 Related Repositories](#0x06-related-repositories)
- [0x07 Benchmark & Evaluation](#0x07-benchmark--evaluation)
  - [Benchmark Matrix](#benchmark-matrix)
- [0x08 Research trends](#0x08-research-trends)
- [Contribution](#contribution)

<!-- END doctoc generated TOC please keep comment here to allow auto update -->

## 0x00 Papers

### Surveys and related methods

<!-- START AUTO TOPICS -->

- **Surveys** — Compare task definitions, datasets and evaluation protocols.
  - [Spatial-temporal graph neural network for traffic forecasting: An overview and open research issues](https://doi.org/10.1007/s10489-021-02587-w) (2022)
  - [Deep Learning for Spatio-Temporal Data Mining: A Survey](https://doi.org/10.1109/TKDE.2020.3025580) (2022)
  - [Graph Neural Network for Traffic Forecasting: A Survey](https://arxiv.org/abs/2101.11174) (2021)
  - [Urban flow prediction from spatiotemporal data using machine learning: A survey](https://www.sciencedirect.com/science/article/pii/S1566253519303094) (2020)
  - [Deep Learning on Traffic Prediction: Methods, Analysis and Future Directions](https://arxiv.org/abs/2004.08555) (2020)
- **Statistical methods** — Explore uncertainty and combining multiple data sources.
  - [A generalized Bayesian traffic model](https://doi.org/10.1016/j.trc.2019.09.011) (2019)
  - [Probabilistic Data Fusion for Short-Term Traffic Prediction With Semiparametric Density Ratio Model](https://doi.org/10.1109/tits.2018.2866285) (2018)
- **Time series forecasting** — Compare long-sequence and multivariate baselines.
  - [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/pdf/2012.07436.pdf) (2020)
  - [Context-aware Forecasting for Multivariate Stationary Time-series](https://openreview.net/pdf?id=B1xHUiC5tm) (2019)
- **Temporal network embedding** — Study representations of networks that change over time.
  - [Discrete-time Temporal Network Embedding via Implicit Hierarchical Learning in Hyperbolic Space](https://doi.org/10.1145/3447548.3467422) (2021)

<!-- END AUTO TOPICS -->

### Landmark and notable papers

Curators select papers that introduced a research direction or established a reusable baseline. Landmarks appear first in chronological order. The final rows cover additional reference models. Citation counts do not determine selection.

<!-- START AUTO CURATED DIGEST TABLE -->

| Year | Paper | Task | Method Tags | Code | Note |
| --- | --- | --- | --- | --- | --- |
| 2017 | [ST-ResNet](https://arxiv.org/pdf/1610.00081.pdf) | Urban flow prediction | Temporal Convolution | [reimplementation](https://github.com/topazape/ST-ResNet) | AAAI · Models grid inflow and outflow using separate residual branches for recent observations, periodicity and longer trends. |
| 2018 | [DCRNN](https://arxiv.org/abs/1707.01926) | Traffic speed prediction | Diffusion, Graph Convolution, RNN / LSTM, STGNN | [code](https://github.com/liyaguang/DCRNN) | ICLR · Combines bidirectional diffusion on a directed road graph with a recurrent encoder and decoder for multi-step speed forecasts. |
| 2018 | [STGCN](https://doi.org/10.24963/ijcai.2018/505) | Traffic speed prediction | Graph Convolution, STGNN | [code](https://github.com/VeritasYin/STGCN_IJCAI-18) | IJCAI · Alternates temporal and graph convolutions to forecast road speeds without recurrent layers. |
| 2019 | [ASTGCN](https://doi.org/10.1609/aaai.v33i01.3301922) | Traffic flow prediction | Graph Convolution, Graph Attention, STGNN | [code](https://github.com/guoshnBJTU/ASTGCN-2019-pytorch) | AAAI · Combines spatial and temporal attention with graph convolution to model changing traffic flows. |
| 2019 | [Graph WaveNet](https://doi.org/10.24963/ijcai.2019/264) | Traffic speed prediction | Graph Convolution, Temporal Convolution, Adaptive Graph, STGNN | [code](https://github.com/nnzhan/Graph-WaveNet) | IJCAI · Learns an adaptive adjacency matrix and uses dilated causal convolutions to model long histories. |
| 2019 | [ST-MetaNet](https://doi.org/10.1145/3292500.3330884) | Traffic forecasting | Meta-Learning, STGNN, Adaptive Graph | [code](https://github.com/panzheyi/ST-MetaNet) | KDD · Uses geographic attributes to generate location-specific parameters for traffic prediction. |
| 2020 | [AGCRN](https://arxiv.org/abs/2007.02842) | Traffic flow prediction | Graph Convolution, Adaptive Graph | [code](https://github.com/LeiBAI/AGCRN) | NeurIPS · Uses node embeddings to learn both graph structure and node-specific parameters. |
| 2020 | [GMAN](https://arxiv.org/abs/1911.08415) | Traffic forecasting | Transformer | [code](https://github.com/zhengchuanpan/GMAN) | AAAI · Connects past observations to future steps with transform attention to limit error propagation. |
| 2022 | [STEP](https://arxiv.org/pdf/2206.09113.pdf) | Traffic forecasting | Self-Supervised, Transformer, STGNN | [code](https://github.com/GestaltCogTeam/STEP) | KDD · Pretrains a masked time-series encoder to supply long-range context to a forecasting graph network. |
| 2023 | [STAEformer](https://doi.org/10.1145/3583780.3615160) | Traffic forecasting | Transformer | [code](https://github.com/XDZhelheim/STAEformer) | CIKM · Studies how adaptive spatio-temporal embeddings affect a standard Transformer on speed and flow benchmarks. |
| 2024 | [UniST](https://arxiv.org/abs/2402.11838) | Urban spatio-temporal prediction | Foundation Model | [code](https://github.com/tsinghua-fib-lab/UniST) | KDD · Uses prompts to transfer an urban spatio-temporal model across cities and tasks with limited data. |
| 2021 | [STFGNN](https://arxiv.org/abs/2012.09641) | Traffic flow prediction | STGNN | [code](https://github.com/MengzhangLI/STFGNN) | AAAI · STFGNN: fuses multiple spatio-temporal similarity graphs inside one layer. |
| 2020 | [STSGCN](https://ojs.aaai.org/index.php/AAAI/article/view/5438) | Traffic flow prediction | Graph Convolution | [code](https://github.com/Davidham3/STSGCN) | AAAI · STSGCN: synchronous modelling of spatial and temporal correlations in one module. |
| 2015 | [ConvLSTM](https://doi.org/10.48550/arxiv.1506.04214) | Nowcasting | RNN / LSTM | — | NeurIPS · Introduced the ConvLSTM cell used by grid-based spatio-temporal models. |
| 2015 | [Traffic Flow Prediction With Big Data](https://doi.org/10.1109/tits.2014.2345663) | Traffic flow prediction | Autoencoder | — | TITS · Early demonstration that stacked autoencoders beat classical baselines on traffic flow. |

<!-- END AUTO CURATED DIGEST TABLE -->

### Recent advances

Up to three annotated examples from each of the latest two years in the collection, prioritizing available code.

<!-- START AUTO HIGHLIGHTS -->

- **2026** · [6G-conditioned STGNN](https://doi.org/10.1038/s41598-025-32795-0) — Network-condition-aware spatio-temporal modeling
- **2026** · [Attention-Weighted VMD-LSSVM](https://doi.org/10.1049/itr2.70144) — Classical hybrid baseline with attention weighting
- **2026** · [AD-STGCN](https://doi.org/10.1016/j.neunet.2025.108529) — Adaptive dynamic spatial-temporal graph
- **2025** · [Contrastive Pre-training](https://arxiv.org/abs/2503.14980) — Better generalization to new roads
- **2025** · [BiST-IF](https://doi.org/10.1016/j.eswa.2024.125679) — Handles delayed OD observations
- **2025** · [MR-UPF](https://doi.org/10.1016/j.neunet.2024.106900) — Multi-scale regional auxiliary task

<!-- END AUTO HIGHLIGHTS -->

### All papers by year

The list includes surveys, statistical methods and related work. Journal entries use the issue year when available.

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

## 0x01 Tutorial

### Textbook

1. [Urban Computing](https://mitpress.mit.edu/books/urban-computing)
2. [Traffic Flow Dynamics: Data, Models and Simulation](https://link.springer.com/book/10.1007/978-3-642-32460-4)
3. [Transportation Network Analysis](https://link.springer.com/book/10.1007/978-1-4419-6142-6)
4. [Fundamentals of Transportation and Traffic Operations](https://www.elsevier.com/books/fundamentals-of-transportation-and-traffic-operations/garber/978-0-08-102671-7)

### Blogs

1. [Traffic prediction with advanced Graph Neural Networks](https://deepmind.com/blog/article/traffic-prediction-with-advanced-graph-neural-networks)
2. [LibCity Documentation (Quick Start)](https://libcity.ai/quick_start.html)
3. [LibCity Tutorials](https://libcity.ai/tutorials.html)
4. [DCRNN Official Repository](https://github.com/liyaguang/DCRNN)
5. [Traffic-Benchmark (KDD 2021)](https://github.com/tsinghua-fib-lab/Traffic-Benchmark)
6. [PyTorch Geometric Temporal Documentation](https://pytorch-geometric-temporal.readthedocs.io/en/latest/)

## 0x02 DataSource

### Datasets

<!-- START AUTO DATASETS -->

#### Outside China

- [METR-LA](https://github.com/liyaguang/DCRNN) · [Guide](datasets/METR.md) — 207 sensors, five-minute road speeds. Use the DCRNN release for comparisons.
- [PEMS-BAY](https://github.com/liyaguang/DCRNN) · [Guide](datasets/PEMS.md) — 325 sensors, five-minute road speeds. Use the DCRNN release for comparisons.
- [NYC-Bike](https://citibikenyc.com/system-data) · [Guide](datasets/NYC-Bike.md) — Citi Bike trips. Distinguish station counts from gridded BikeNYC variants.
- [NYC-Taxi](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Guide](datasets/NYC-Taxi.md) — TLC trips. Specify the taxi service, zone map or grid, and aggregation window.
- [PEMS03](https://github.com/Davidham3/STSGCN) — 358 sensors, five-minute flow in the STSGCN and STFGNN experiments.
- [PEMS04](https://github.com/XDZhelheim/STAEformer) — 307 sensors, five-minute flow. Keep flow and speed benchmarks separate.
- [PEMS07](https://github.com/XDZhelheim/STAEformer) — 883 sensors, five-minute flow. Keep flow and speed benchmarks separate.
- [PEMS08](https://github.com/XDZhelheim/STAEformer) — 170 sensors, five-minute flow. Keep flow and speed benchmarks separate.
- [PeMSD7(M)](https://github.com/VeritasYin/STGCN_IJCAI-18) — STGCN speed benchmark with 228 stations. Separate from the PEMS07 flow dataset.
- [PeMSD7(L)](https://github.com/VeritasYin/STGCN_IJCAI-18) — STGCN speed benchmark with 1026 stations. Separate from the PEMS07 flow dataset.
- [NYC-TOD2018](https://doi.org/10.1016/j.eswa.2025.130095) — New York OD demand, 2018 variant.
- [NYC-TOD2019](https://doi.org/10.1016/j.eswa.2025.130095) — New York OD demand, 2019 variant.
- [PEMS-SF (UCI)](https://archive.ics.uci.edu/dataset/204/pems+sf) — Station occupancy fractions, not the PEMS-BAY speed series.
- [Seattle Loop Detector](https://github.com/zhiyongc/Seattle-Loop-Data) — Inductive loop speed and flow.
- [Queensland road data](https://www.data.qld.gov.au/dataset/road-location-and-traffic-data) — Road locations and traffic volumes.
- [Cityscapes](https://www.cityscapes-dataset.com) — Urban scene understanding.
- [Grand Central Station](https://www.ee.cuhk.edu.hk/~xgwang/grandcentral.html) — Pedestrian movements at a railway station.
- [LEHD](https://lehd.ces.census.gov/data/) — Origin–destination commute flows.
- [PLUTO](https://www.nyc.gov/site/planning/data-maps/open-data/dwn-pluto-mappluto.page) — Land use and tax lot attributes.

#### China

- [BJER4](https://arxiv.org/abs/1709.04875) — Beijing ring road speed data used by STGCN.
- [TaxiBJ](https://arxiv.org/abs/1610.00081) — Gridded taxi inflow and outflow. Check the selected time spans.
- [BJ_FLOW](https://github.com/panzheyi/ST-MetaNet) — Hourly flows on the 32 × 32 Beijing grid released with ST-MetaNet.
- [Xiamen](https://arxiv.org/abs/1911.08415) — Traffic volume measured at 95 sensors in GMAN.
- [HZMetro](https://github.com/CodeZx6/BiST-IF) — Metro origin–destination demand.
- [ApolloScape](https://github.com/ApolloScapeAuto/dataset-api/tree/master/trajectory_prediction) — Camera, LiDAR and annotated trajectories under different lighting and traffic conditions.
- [DiDi Gaia Initiative](https://outreach.didichuxing.com/) — Road network, road attributes and traffic state.
- [Baidu Open Data](https://ai.baidu.com/broad/download?dataset=traffic) — Traffic flow release.
- [HZJTD](http://www.hzjtydzs.com/index2.html) — Speed, traffic and congestion on 202 urban roads.

<!-- END AUTO DATASETS -->

### ETA

1. [Shenzhen ride-hailing trajectory dataset (SIGSPATIAL 2021 GISCUP ETA)](https://outreach.didichuxing.com/app-vue/DatasetProjectDetail?id=1028)

### Website

- [Caltrans PeMS](https://pems.dot.ca.gov/)
- [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration)
- [data.world](https://data.world/datasets/traffic)
- [INRIX](https://datarade.ai/data-providers/inrix/profile) — Commercial data

## 0x03 Toolkits

<!-- START AUTO TOOLKITS -->

- [LibCity](https://libcity.ai) — Unified platform: 60+ traffic prediction models, data + evaluation
- [PyTorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/en/latest/) — Spatio-temporal GNN layers on PyG
- [Traffic-Benchmark](https://github.com/tsinghua-fib-lab/Traffic-Benchmark) — KDD 2021 benchmark + reproducible pipelines
- [BasicTS](https://github.com/GestaltCogTeam/BasicTS) — Standard time-series forecasting benchmark suite
- [OpenSTL](https://github.com/chengtan9907/OpenSTL) — Spatio-temporal predictive learning benchmark
- [Open Source Routing Machine](http://project-osrm.org) — Routing / ETA backend for road networks
- [UrbanPy](https://github.com/EL-BID/urbanpy) — Urban data download + accessibility analysis
- [transdim](https://github.com/xinychen/transdim) — Spatio-temporal imputation + prediction baselines

<!-- END AUTO TOOLKITS -->

## 0x04 Conferences & Journals

1. ACM SIGSPATIAL SpatialDI
2. [IEEE Transactions on Intelligent Transportation Systems](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6979)
3. [Association for the Advancement of Artificial Intelligence](https://www.aaai.org)

## 0x05 Research Group

### Company

<!-- START AUTO COMPANIES -->

- [Urban Computing](http://urban-computing.com/yuzheng)
- [Google DeepMind](https://deepmind.google/)
- [Waymo Research](https://waymo.com/research/)
- [Baidu Apollo](https://apollo.auto/)

<!-- END AUTO COMPANIES -->

### College

<!-- START AUTO COLLEGES -->

- [Beijing Jiaotong University - Dr. Huaiyu Wan's group](http://faculty.bjtu.edu.cn/8793/) — Data mining and information extraction. e.g. Spatio-temporal data mining, social network mining, text information extraction and application of knowledge graph.
- [Tsinghua University - Future Intelligence Lab (FIB)](https://fi.ee.tsinghua.edu.cn/) — urban science, spatio-temporal modeling, and large-scale AI systems.
- [Tongji University - ITS Research Center (Prof. Xiaoguang Yang)](https://itscenter.tongji.edu.cn/) — traffic system engineering, traffic control, public transportation systems, and ITS.
- [Tongji University - STEP Lab (Prof. Yuchuan Du)](https://steps.tongji.edu.cn/) — traffic sensing, transport infrastructure intelligence, and AI for transportation systems.
- [Central South University - Institute of Intelligent Measurement, Control and Information Technology](https://stte.csu.edu.cn/info/1031/5767.htm) — sensing, diagnosis, and intelligent collaboration for transportation systems.
- [Central South University - Institute of Intelligent Simulation and Decision for Integrated Transport](https://stte.csu.edu.cn/info/1031/5764.htm) — transport optimization, simulation, and data-driven decision support.
- [Southwest Jiaotong University - Intelligent Design Lab for Complex Transportation Systems](https://idctslab.swjtu.edu.cn/) — data-driven and AI-based methods for complex transportation system design.
- [UC Berkeley - Institute of Transportation Studies (ITS)](https://its.berkeley.edu/) — transportation systems analysis, ITS, traffic operations, and mobility research.
- [UC Berkeley - PATH](https://its.berkeley.edu/research-centers/path) — intelligent transportation systems, connected/autonomous mobility, and corridor management.
- [MIT - Senseable City Lab](https://senseable.mit.edu/) — data-driven urban science, mobility analytics, and real-time city sensing.
- [UCL - Centre for Advanced Spatial Analysis (CASA)](https://www.ucl.ac.uk/casa) — urban analytics, spatial-temporal modeling, and computational city science.
- [NTU Singapore - Transport Research Centre (TRC)](https://www.ntu.edu.sg/trc) — land transport systems, public transport, and data-driven mobility research.

<!-- END AUTO COLLEGES -->

## 0x06 Related Repositories

1. [Hugging Face papers](https://huggingface.co/papers/trending)

2. https://github.com/topics/traffic-prediction

3. [Awesome-Trajectory-Prediction](https://github.com/xuehaouwa/Awesome-Trajectory-Prediction)

4. [traffic_prediction](https://github.com/aprbw/traffic_prediction)

5. [transdim](https://github.com/xinychen/transdim)

   Tools for spatio-temporal imputation and prediction.

6. [Urban Data Party](https://www.udparty.com/index.php/lists/cases?page=0&keyword=交通)

7. [Multivariate Time Series Forecasting](https://huggingface.co/papers/trending)

8. [deep-learning-time-series](https://github.com/Alro10/deep-learning-time-series)

9. [GNN paper](https://github.com/thunlp/GNNPapers#traffic-network)

10. [Discovering millions of datasets on the web](https://blog.google/products/search/discovering-millions-datasets-web/)

11. [LibCity](https://libcity.ai)
    An open platform for traffic forecasting models, datasets and evaluation.

12. [GNN4Traffic](https://github.com/jwwthu/GNN4Traffic)

13. [Traffic trajectory data/tools/papers collection](https://zhuanlan.zhihu.com/p/119425995)

14. [AGC-net](https://github.com/zhengdaoli/AGC-net)

15. [Forecasting on New Roads](https://github.com/mattchrlw/forecasting-on-new-roads)

## 0x07 Benchmark & Evaluation

1. Task definition: Focus on short-term traffic flow/speed forecasting, typically evaluated with multi-horizon predictions (15/30/60 minutes).
2. Common datasets: METR-LA and PEMS-BAY are the most widely used public benchmarks. Recommend documenting time granularity, sampling interval, missing rate, and spatial coverage.
3. Common metrics: MAE, RMSE, MAPE. Recommend reporting metrics across multiple horizons, not a single step.
4. Splits: Use chronological train/val/test splits to avoid leakage from random splits.
5. Reproducibility: Provide random seeds, hardware details, training time, and parameter counts.

### Benchmark Matrix

<!-- START AUTO BENCHMARK -->

| Dataset | Region | Signal | Spatial unit | Interval | Example horizons | Metrics | Split |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [METR-LA](datasets/METR.md) | Los Angeles, US | Speed | 207 | 5 min | 15/30/60 min | MAE, RMSE, MAPE | Chronological |
| [PEMS-BAY](datasets/PEMS.md) | Bay Area, US | Speed | 325 | 5 min | 15/30/60 min | MAE, RMSE, MAPE | Chronological |
| [NYC-Bike](datasets/NYC-Bike.md) | New York, US | Bike demand | Stations or grid | Varies | 30/60 min | MAE, RMSE, MAPE | Varies |
| [NYC-Taxi](datasets/NYC-Taxi.md) | New York, US | Taxi demand / OD | Zones or grid | Varies | 30/60 min | MAE, RMSE, MAPE | Varies |

<!-- END AUTO BENCHMARK -->

The [DCRNN data preparation script](https://github.com/liyaguang/DCRNN/blob/master/scripts/generate_training_data.py) splits ordered windows into approximately 70% train, 10% validation and 20% test. Record the time boundaries and missing-value mask. NYC trip records require study-specific aggregation and splits.

## 0x08 Research trends

[Explore trends](https://coolgiserz.github.io/Awesome-Traffic-Prediction/trends/). Monthly charts use [unreviewed candidates](updates/monthly-paper-candidates.md). Yearly charts count each catalog paper once. They describe the sample included in this collection.

Latest monthly title-term word cloud:

![Monthly Paper Word Cloud](updates/wordcloud/monthly-paper-wordcloud-latest.png)

Latest Top-K term frequency chart:

![Monthly Top Terms](updates/wordcloud/monthly-paper-wordcloud-topk-latest.png)

Yearly hotspot comparison:

![Yearly Hotspot Trend](updates/hotspots/yearly-hotspots-trend.png)

Yearly theme trend lines:

![Yearly Theme Trends](updates/hotspots/yearly-theme-trends.png)

## Contribution

To make contributions on this repo, visit [here](./CONTRIBUTION.md)

<!-- links -->

[forks-shield]: https://img.shields.io/github/forks/Coolgiserz/Awesome-Traffic-Prediction.svg?style=flat-square
[forks-url]: https://github.com/Coolgiserz/Awesome-Traffic-Prediction/network/members
[stars-shield]: https://img.shields.io/github/stars/Coolgiserz/Awesome-Traffic-Prediction.svg?style=flat-square
[stars-url]: https://github.com/Coolgiserz/Awesome-Traffic-Prediction/stargazers
