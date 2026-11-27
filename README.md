# 论文方法代码：可靠性引导图迁移

本目录整理自 `codex/reliability-graph-transfer-100leaves` 分支的当前工作区，包含尚未提交的最新配置与实验入口。源分支提交为 `8bbc3b9`，实际文件内容以本目录及 `SOURCE_MANIFEST.json` 的文件摘要为准。

## 当前方法

- 客户端：多头注意力构造样本关系图，与可靠性加权的全局图融合；经过 Top-k 后输入一条 GCN 编码路径。
- 缺失视图样本行直接使用服务器可靠性图。
- 图重构同时约束全局图和固定 RBF 局部图，保留特征重构。
- 聚类使用 Student's t 分布及 KL 损失，KL 按图行可靠性和伪标签置信度加权。
- 服务器：用轮廓系数权重聚合图与特征，估计跨视图边可靠性，聚类生成中心、软分配及伪标签并下发。

默认配置：Top-k 10，预训练 200 轮，每次通信本地训练 200 轮，通信 3 轮，模型种子 3，缺失掩码种子 42。默认数据集为 100Leaves，缺失率为 0.5。

## 安装与运行

在本目录下执行，建议使用独立 Python 3.10 环境。依赖文件记录的是最近本机实验所用版本；其中 PyTorch 为 CUDA 12.1 版本。当前实验入口要求可用的 CUDA GPU。

```powershell
python -m pip install -r requirements.txt
python run.py --dataset 100Leaves --missing-rate 0.7
```

已有本机环境也可以直接运行：

```powershell
& 'C:\Users\28014\FIMCFG\venv\Scripts\python.exe' run.py --dataset 100Leaves --missing-rate 0.7
```

关闭客户端注意力、改用 RBF 局部图作为对照：

```powershell
python run.py --dataset 100Leaves --missing-rate 0.7 --no-attention
```

其他数据集示例：

```powershell
python run.py --dataset Handwritten --missing-rate 0.5
python run.py --dataset Scene-15 --missing-rate 0.5
```

可用参数：`--seed`、`--pretrain-epochs`、`--local-epochs`、`--communications`。参数 `--mode fixed` 只关闭传播图的可靠性迁移；它仍保留当前实验入口的加权 KL，不能当作原始 FIMCFG 基线。

## 目录与输出

| 文件或目录 | 用途 |
|---|---|
| `run.py` | 默认启用可靠性迁移的统一入口 |
| `config.py` | 数据集、网络维度、损失权重配置 |
| `models/FIMCFG.py` | 通信流程 |
| `models/FIMCFGClient.py` | 客户端传播图、训练与加权 KL |
| `models/FIMCFGServer.py` | 服务器图融合、可靠性估计和聚类 |
| `models/baseModels.py` | 注意力、单路 GCN、解码器和聚类层 |
| `utils/` | 数据加载、缺失掩码、图工具、评估 |
| `experiments/` | 实验入口与日志统计 |
| `data/` | 本机现有的三个 MAT 数据文件 |
| `reference_results/` | 最近两次缺失率 0.7 实验记录，供对照 |
| `requirements.txt` | 最近本机运行环境的直接依赖版本 |
| `SOURCE_MANIFEST.json` | 来源和文件 SHA256 摘要 |

新实验写入 `logs/` 和 `results/`。JSON 保存逐轮 ACC/NMI/ARI、图检查、KL 统计及完整配置。重复相同设置会覆盖同名结果，应先备份需要保留的运行记录。

现有入口记录轮末 KL 统计和逐轮聚类指标；没有逐 epoch 全部损失、Q/P 分布及 SwanLab 接入。

## 参考实验

100Leaves、缺失率 0.7、种子 3，预训练 200 轮，本地 200 轮，通信 3 轮：

| 版本 | ACC | NMI | ARI |
|---|---:|---:|---:|
| RBF 局部图 + 可靠性迁移 + 加权 KL | 0.6969 | 0.8258 | 0.5367 |
| 注意力图 + 可靠性迁移 + 加权 KL | 0.7088 | 0.8251 | 0.5448 |

以上为既有单种子结果，本次整理没有重新训练。整理后的默认开关和运行元数据保存有所完善，核心模型计算沿用源版本。

本方法基于原始 FIMCFG 项目 https://github.com/PaddiHunter/FIMCFG 修改。公开或投稿时请注明原方法与代码来源，并核对数据集和上游代码的使用条件。
