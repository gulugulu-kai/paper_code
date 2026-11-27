# 100Leaves 缺失率 0.7：可靠性图迁移实验

## 方法与设置

- 分支：`codex/reliability-graph-transfer-100leaves`
- 客户端传播图：固定 RBF 局部图与可靠性加权全局图融合，不使用注意力。
- 服务器图聚合：轮廓系数加权；估计并下发跨视图边可靠性。
- 客户端 KL：按图行可靠性与伪标签置信度加权。
- Top-k：10；预训练：200 轮；本地训练：每轮 200 轮；通信：3 轮。
- 随机种子：3；缺失掩码种子：42；设备：CUDA。

## 逐轮指标

| 通信轮次 | ACC | NMI | ARI |
|---:|---:|---:|---:|
| 1 | 0.7138 | 0.8274 | 0.5518 |
| 2 | 0.7012 | 0.8273 | 0.5446 |
| 3（最终） | **0.6969** | **0.8258** | **0.5367** |

最终结果：ACC=0.6969，NMI=0.8258，ARI=0.5367。单随机种子结果，仅作初步对照。

## 产物

- [详细指标与图可靠性统计](100leaves_reliable_rbf_silhouette_weightedkl_missing0p7_seed3_p200_e200_c3.json)
- [完整运行日志](../logs/100leaves_reliable_rbf_silhouette_weightedkl_missing0p7_seed3_p200_e200_c3.log)
