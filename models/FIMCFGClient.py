import numpy as np
import torch.optim
from sklearn.cluster import KMeans
from sklearn.utils import shuffle

from utils.datasets import *
from models.baseModels import *
from utils.graph_adjacency import keep_topk_adjacency
from torch.nn.functional import normalize
import torch.nn as nn
from utils.loss import *
from utils.util import *
from utils.evaluation import *
import matplotlib.pyplot as plt
import torch.nn.functional as F


class FIMCFGClient(nn.Module):
    def __init__(self, config, view_idx):
        super(FIMCFGClient, self).__init__()
        self._config = config
        self._view_idx = view_idx
        self._n_clusters = config['n_clustering']

        self.gnnEncoder = SingleGraphEncoder(config['Autoencoder']['gatEncoder1'][view_idx])
        self.graphAttention = MultiHeadGraphAttention(
            input_dim=config['Autoencoder']['gatEncoder1'][view_idx][0],
            num_heads=config['training'].get('attention_heads', 4),
            head_dim=config['training'].get('attention_head_dim', 32),
            global_bias=config['training'].get('attention_global_bias', 1.0),
            topk=config['training'].get('attention_topk', config['topk']),
        )
        self.attention_alpha = float(config['training'].get('attention_alpha', 0.5))
        self.propagation_topk = int(config['training'].get('propagation_topk', config['topk']))
        self.rbf_temperature = float(config['training'].get('rbf_temperature', 1.0))
        self.gnnDecoder = GraphDecoder(method=self._config['method'])
        self.deepClusterLayer = DeepClusterLayer(config['n_clustering'],config['o_dim'])
        encoded_dim = config['Autoencoder']['gatEncoder1'][view_idx][-1]
        self.fusionNet = nn.Sequential(
            nn.Linear(encoded_dim, config['o_dim']),
            nn.BatchNorm1d(config['o_dim']),
            nn.ReLU(),
        )

        self.X_hat=None
        self.adj_v_hat=None

    def _build_rbf_target(self, X, adj_glo, mask_vector):
        """构造固定 RBF 局部目标，并用全局图补齐涉及缺失视图的边。"""
        distance = torch.cdist(X, X, p=2).pow(2).clamp_min(0.0)
        similarity = torch.exp(-distance / max(self.rbf_temperature, 1e-12))
        observed = mask_vector.to(device=X.device, dtype=torch.bool)
        observed_pairs = observed[:, None] & observed[None, :]
        candidate_scores = similarity.masked_fill(~observed_pairs, float('-inf'))
        k = min(int(self._config['topk']), max(int(observed.sum().item()), 1))
        neighbor_indices = torch.topk(candidate_scores, k=k, dim=1).indices
        neighbor_mask = torch.zeros_like(similarity, dtype=torch.bool)
        neighbor_mask.scatter_(1, neighbor_indices, True)
        neighbor_mask &= observed_pairs
        local_graph = similarity * neighbor_mask.to(similarity.dtype)
        local_graph = torch.maximum(local_graph, local_graph.t())
        # 缺失样本整行直接取服务器图；可观测行保留 RBF 先验。
        target = torch.where(observed[:, None], local_graph, adj_glo).detach()
        return target

    @staticmethod
    def _build_reliable_global(adj_glo, graph_confidence):
        weighted = adj_glo * graph_confidence
        return weighted * (adj_glo.sum(1, keepdim=True) /
                           weighted.sum(1, keepdim=True).clamp_min(1e-12))

    def _build_propagation_graph(self, X, adj_glo, mask_vector, graph_confidence=None):
        reliability = bool(self._config['training'].get('reliability_enabled', False))
        use_attention = bool(self._config['training'].get('use_attention_graph', True))
        if not use_attention:
            # 无注意力版本：使用固定 RBF 局部图与服务器全局图融合。
            global_graph = adj_glo
            if reliability:
                if graph_confidence is None:
                    raise ValueError('可靠性图迁移需要服务器下发的边可信度')
                global_graph = self._build_reliable_global(adj_glo, graph_confidence)
                active = (adj_glo > 0).float()
                row_confidence = (graph_confidence * active).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)
                local_weight = (1.0 - row_confidence).clamp(0.25, 0.75)
            else:
                local_weight = torch.full((X.shape[0], 1), 0.5, device=X.device, dtype=X.dtype)
            local_graph = self._build_rbf_target(X, global_graph, mask_vector)
            graph = local_weight * local_graph + (1.0 - local_weight) * global_graph
            graph = keep_topk_adjacency(graph, self.propagation_topk)
            # 缺失行没有本地 RBF 结构，直接迁移服务器图。
            return torch.where(mask_vector[:, None], graph, global_graph).clamp_min(0.0)
        if reliability:
            if graph_confidence is None:
                raise ValueError('可靠性图迁移需要服务器下发的边可信度')
            # 只调整现有全局边的相对权重，保持每行总权重的量级。
            global_graph = self._build_reliable_global(adj_glo, graph_confidence)
            # 注意力模块也使用可信度修正后的先验，避免低可信边从注意力支路绕过抑制。
            attention_graph = self.graphAttention(X, global_graph, mask_vector)
            active = (adj_glo > 0).float()
            row_confidence = (graph_confidence * active).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)
            alpha = (1.0 - row_confidence).clamp(0.25, 0.75)
            graph = alpha * attention_graph + (1.0 - alpha) * global_graph
        else:
            global_graph = adj_glo
            attention_graph = self.graphAttention(X, global_graph, mask_vector)
            graph = self.attention_alpha * attention_graph + (1.0 - self.attention_alpha) * adj_glo
        graph = keep_topk_adjacency(graph, self.propagation_topk)
        # 缺失行只接收服务器图；可靠性版本按跨视图共识调整边权。
        return torch.where(mask_vector[:, None], graph, global_graph).clamp_min(0.0)

    def predict(self, h, centroid=None):
        self.cluster = ClusterLayer(self._n_clusters, init_centers=centroid)
        centers, q, p, _ = self.cluster(h)
        return q, p, centers


    def pretrain(self,X,mask_vector,optimizer,device):
        criterion_rec = nn.MSELoss(reduction='sum')
        sim_mat_v=get_similarity_matrix(X,method=self._config['method'],norm=False)
        adj_v=get_masked_adjacency_matrix(sim_mat_v, k=self._config['topk'])
        adj_v=get_masked_similarity_matrix(adj_v,k=self._config['topk'])
        for k in range(self._config['training'].get('pretrain_epoch', 200)):
            h_v=self.gnnEncoder.pretrain_model(X,normalize_adj(adj=adj_v))
            adj_v_hat=get_similarity_matrix(h_v,method=self._config['method'],norm=False)
            adj_v_hat=get_masked_similarity_matrix(adj_v_hat,k=self._config['topk'])
            loss=criterion_rec(adj_v_hat,adj_v)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        h_v = self.gnnEncoder.pretrain_model(X, normalize_adj(adj_v))

        return h_v.detach()



    def client_train(self, X, adj_glo, graph_confidence, u_glo, s_glo, p_glo, mask_vector, optimizer, logger,
                     accumulated_metrics,
                     device):
        torch.autograd.set_detect_anomaly(True)
        LOSS = []
        lamb_re_g = self._config['training']['lamb_re']
        lamb_re_c=self._config['training']['lamb_re_f']
        lamb_kl = self._config['training']['lamb_kl']
        lamb_rbf = self._config['training'].get('lamb_rbf', 1.0)
        lamb_project = self._config['training'].get('lamb_project', 1.0)

        epochs = self._config['training']['epoch']
        batch_size = self._config['training']['batch_size']
        batch_size = batch_size if X.shape[0] > batch_size else X.shape[0]

        criterion_rec_g = nn.MSELoss(reduction='mean')
        criterion_kl = KLLoss().to(device)
        criterion_rec_c=nn.MSELoss(reduction='mean')
        reliability_weighted_kl = bool(self._config['training'].get('reliability_weighted_kl', False))
        kl_weight_floor = float(self._config['training'].get('kl_weight_floor', 1e-3))
        last_kl_stats = None

        if u_glo is not None:
            self.deepClusterLayer.init_parameters(u_glo)

        if self.X_hat is not None:
            with torch.no_grad():
                X[~mask_vector,:]=self.X_hat[~mask_vector,:]
        adj_rbf = self._build_rbf_target(X, adj_glo, mask_vector)

        for k in range(epochs):
            adj_prop = self._build_propagation_graph(X, adj_glo, mask_vector, graph_confidence)
            if k == 0:
                max_neighbors = int(torch.count_nonzero(adj_prop[mask_vector], dim=1).max().item())
                expected_missing = adj_glo if not self._config['training'].get('reliability_enabled', False) else self._build_reliable_global(adj_glo, graph_confidence)
                missing_rows_equal = bool(torch.allclose(adj_prop[~mask_vector], expected_missing[~mask_vector]))
                logger.info(
                    "客户端 %s 融合图最大非零邻居数=%s；缺失行与全局图一致=%s",
                    self._view_idx, max_neighbors, missing_rows_equal,
                )
                if max_neighbors > self.propagation_topk or not missing_rows_equal:
                    raise RuntimeError("Top-k 传播图或缺失行覆盖未满足预期")
            h_encoded, X_hat = self.gnnEncoder(X, normalize_adj(adj_prop))
            h = self.fusionNet(h_encoded)

            centers, q_v, p_v, labels = self.deepClusterLayer(h)

            # 编码特征生成一张预测图，同时对齐全局图与固定 RBF 先验。
            adj_hat = self.gnnDecoder(h_encoded)
            loss_u = criterion_rec_g(adj_hat, adj_glo) + lamb_rbf * criterion_rec_g(adj_hat, adj_rbf)
            # 投影后的聚类特征仍承担原融合模块的全局图重构约束。
            adj_hat_h = self.gnnDecoder(h)
            loss_d = criterion_rec_g(adj_hat_h, adj_glo)
            loss_rec_g = lamb_re_g * loss_u + lamb_project * loss_d
            loss=loss_rec_g

            X_complete=X[mask_vector,:]
            X_hat_complete=X_hat[mask_vector,:]
            X_complete,X_hat_complete=shuffle(X_complete,X_hat_complete)
            loss_rec_c=0.0
            for batch_X,batch_X_hat,batch_No in next_batch(X_complete,X_hat_complete,batch_size=batch_size):
                loss_rec_c += lamb_re_c*criterion_rec_c(batch_X, batch_X_hat)
            loss += loss_rec_c

            if p_glo is not None:
                kl_target = p_glo.detach().to(device=q_v.device, dtype=q_v.dtype)
                confidence_distribution = (s_glo if s_glo is not None else p_glo).detach().to(
                    device=q_v.device, dtype=q_v.dtype)
            else:
                kl_target = p_v.detach()
                confidence_distribution = q_v.detach()

            if reliability_weighted_kl:
                eps = 1e-12
                if graph_confidence is None:
                    graph_row_conf = torch.ones(q_v.shape[0], device=q_v.device, dtype=q_v.dtype)
                else:
                    active_edges = (adj_glo > 0).to(q_v.dtype)
                    graph_row_conf = ((active_edges * graph_confidence.to(q_v.device, q_v.dtype)).sum(dim=1) /
                                      active_edges.sum(dim=1).clamp_min(1.0)).clamp(0.0, 1.0)
                entropy = -(confidence_distribution.clamp_min(eps) *
                            confidence_distribution.clamp_min(eps).log()).sum(dim=1)
                label_conf = (1.0 - entropy / np.log(confidence_distribution.shape[1])).clamp(0.0, 1.0)
                sample_weight = (graph_row_conf * label_conf).detach()
                sample_weight = sample_weight.clamp_min(kl_weight_floor)
                kl_per_sample = (kl_target * (kl_target.clamp_min(eps).log() -
                                              q_v.clamp_min(eps).log())).sum(dim=1)
                loss_kl_raw = (sample_weight * kl_per_sample).sum() / sample_weight.sum().clamp_min(eps)
                last_kl_stats = (float(loss_kl_raw.detach()), float(sample_weight.mean()),
                                 float(label_conf.mean()), float(graph_row_conf.mean()))
            else:
                loss_kl_raw = criterion_kl(q_v, kl_target, reduction='mean')
            loss_kl = lamb_kl * loss_kl_raw

            loss += loss_kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if last_kl_stats is not None:
            logger.info(
                "客户端 %s 加权KL统计：loss=%.6f，样本权重均值=%.6f，标签置信度均值=%.6f，图行可靠性均值=%.6f",
                self._view_idx, *last_kl_stats,
            )

        with torch.no_grad():
            adj_prop = self._build_propagation_graph(X, adj_glo, mask_vector, graph_confidence)
            h_encoded, X_hat = self.gnnEncoder(X, normalize_adj(adj_prop))
            h = self.fusionNet(h_encoded)
            self.X_hat=X_hat
            u, _, _, pred_y = self.deepClusterLayer(h)
            q, p_v, _ = self.predict(h=h, centroid=u)
            w_view, w_sample = self.cluster.get_weight(h)
        return h.detach(), w_view, w_sample, LOSS,  pred_y
