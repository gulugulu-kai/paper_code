import numpy as np
import torch.optim
from sklearn.cluster import KMeans
from sklearn.utils import shuffle

from utils.datasets import *
from models.baseModels import *
from torch.nn.functional import normalize
import torch.nn as nn
from utils.loss import *
from utils.util import *
from utils.evaluation import *
import matplotlib.pyplot as plt



class FIMCFGServer(nn.Module):
    def __init__(self, config):
        super(FIMCFGServer, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._config = config
        self._view_num = config['view_num']
        self.init_centroid = None
        self._n_clusters = config['n_clustering']
        self.graph_confidence = None
        self.graph_consistency_weights = None
        self.graph_consistency_scores = None

    @torch.no_grad()
    def _consistency_weighted_graph(self, sim_list, mask):
        """用留一视图邻居共识给客户端图打分，并按可观测样本对归一化聚合。"""
        observed = mask.bool()
        n, views = observed.shape
        eye = torch.eye(n, device=mask.device, dtype=torch.bool)
        pair_masks, weighted_graphs, binary_graphs = [], [], []
        for view, sim in enumerate(sim_list):
            pair_mask = observed[:, view, None] & observed[None, :, view] & ~eye
            masked_scores = sim.detach().clone().masked_fill(~pair_mask, float('-inf'))
            k = min(int(self._config['topk']), max(int(observed[:, view].sum().item()) - 1, 1))
            indices = masked_scores.topk(k, dim=1).indices
            selected = torch.zeros_like(pair_mask)
            selected.scatter_(1, indices, True)
            selected &= pair_mask
            selected = selected | selected.t()
            pair_masks.append(pair_mask)
            binary_graphs.append(selected.float())
            weighted_graphs.append(sim.detach().clamp_min(0.0) * selected.float())

        scores = []
        for view in range(views):
            other_count = torch.zeros((n, n), device=mask.device)
            other_support = torch.zeros_like(other_count)
            for other in range(views):
                if other == view:
                    continue
                other_count += pair_masks[other].float()
                other_support += binary_graphs[other] * pair_masks[other].float()
            valid = pair_masks[view] & (other_count > 0)
            consensus = other_support / other_count.clamp_min(1.0)
            # 用候选边并集评分，避免共同非边过多导致一致性虚高。
            candidate = valid & ((binary_graphs[view] > 0) | (consensus > 0))
            if bool(candidate.any()):
                score = 1.0 - (binary_graphs[view] - consensus).abs()[candidate].mean()
            else:
                score = torch.tensor(0.5, device=mask.device)
            scores.append(score.clamp(0.0, 1.0))
        scores = torch.stack(scores)
        temperature = max(float(self._config['training'].get('graph_consistency_temperature', 0.1)), 1e-6)
        weights = F.softmax(scores / temperature, dim=0)

        numerator = torch.zeros((n, n), device=mask.device)
        denominator = torch.zeros_like(numerator)
        for view in range(views):
            available = pair_masks[view].float()
            numerator += weights[view] * weighted_graphs[view]
            denominator += weights[view] * available
        fused = numerator / denominator.clamp_min(1e-12)
        fused = torch.maximum(fused, fused.t())
        self.graph_consistency_scores = scores.detach()
        self.graph_consistency_weights = weights.detach()
        return fused

    @torch.no_grad()
    def _edge_confidence(self, features_list, mask):
        """依据可观测视图的 Top-k 邻居共识估计每条边的可信度。"""
        observed = mask.bool()
        n, views = observed.shape
        support = torch.zeros((n, n), device=mask.device)
        available = torch.zeros_like(support)
        eye = torch.eye(n, device=mask.device, dtype=torch.bool)
        for view, features in enumerate(features_list):
            pairs = observed[:, view, None] & observed[None, :, view]
            scores = get_similarity_matrix(features.detach(), method=self._config['method'])
            scores = scores.masked_fill(~pairs, float('-inf'))
            indices = scores.topk(min(self._config['topk'], n), dim=1).indices
            selected = torch.zeros_like(pairs)
            selected.scatter_(1, indices, True)
            selected &= pairs & ~eye
            support += selected.float()
            available += (pairs & ~eye).float()
        # Beta(1,1) 平滑避免单视图可用时给出虚假的 0/1 确定性。
        confidence = (support + 1.0) / (available + 2.0)
        confidence.fill_diagonal_(1.0)
        return confidence

    def pre_aggregate(self, h_v_list, mask):
        self.graph_confidence = self._edge_confidence(h_v_list, mask)
        sim_mat_v_list=[]
        for idx in range(len(h_v_list)):
            sim_mat_v=get_similarity_matrix(h_v_list[idx], method=self._config['method'], norm=False)
            sim_mat_v *= mask[:, idx].reshape(-1, 1)
            sim_mat_v_list.append(sim_mat_v)
        sim_mat_glo = sum(sim_mat_v_list) / len(sim_mat_v_list)
        adj_glo = get_masked_adjacency_matrix(sim_mat_glo, k=self._config['topk'])

        return adj_glo


    def forward(self, h_list,  w_view_list, w_sample_list, logger, mask=None):
        if mask is not None:
            self.graph_confidence = self._edge_confidence(h_list, mask)
        sim_mat_hat_list=[]
        for h_v in h_list:
            sim_mat_hat = get_similarity_matrix(h_v, method=self._config['method'])
            sim_mat_hat_list.append(sim_mat_hat)
        with torch.no_grad():
            graph_aggregation = self._config['training'].get('graph_aggregation', 'silhouette')
            if graph_aggregation == 'consistency':
                if mask is None:
                    raise ValueError('图一致性聚合需要客户端样本可观测掩码')
                adj_glo = self._consistency_weighted_graph(sim_mat_hat_list, mask)
                logger.info('graph consistency scores: %s; weights: %s',
                            self.graph_consistency_scores.detach().cpu().tolist(),
                            self.graph_consistency_weights.detach().cpu().tolist())
            else:
                instance_weight_list = []
                for w_sample, sim_mat_hat in zip(w_sample_list, sim_mat_hat_list):
                    w_sample = w_sample.reshape(len(w_sample), 1)
                    w_sample = np.tile(w_sample, sim_mat_hat.shape[0])
                    w_sample = torch.tensor(w_sample)
                    instance_weight_list.append(w_sample)
                stacked_instance_weight = torch.stack(instance_weight_list)
                stacked_instance_weight = F.softmax(stacked_instance_weight, dim=0)
                stacked_adj_hat = torch.stack(sim_mat_hat_list)
                stacked_instance_weight = stacked_instance_weight.to(self.device)
                stacked_adj_hat = stacked_adj_hat.to(self.device)
                stacked_adj_glo_hat = stacked_instance_weight * stacked_adj_hat
                adj_glo = torch.sum(stacked_adj_glo_hat, dim=0)/len(sim_mat_hat_list)

            view_weight = torch.tensor(w_view_list)
            view_weight = 1.0 + torch.log(1.0 + view_weight / torch.abs(view_weight).sum())
            logger.info(f'view_weight:{view_weight}')
            for i in range(len(h_list)):
                h_list[i] = h_list[i] * view_weight[i]
            h_glo = torch.cat(h_list, dim=1)

            self.cluster = ClusterLayer(self._n_clusters)
            h_glo = h_glo.to(self.device)

            self.init_centroid, s_glo, p_glo, y_pred = self.cluster(h_glo,self.init_centroid)

            begin = 0
            end = 0
            u_glo_list = []
            for i in range(len(h_list)):
                end += h_list[i].shape[1]
                u_glo_list.append(self.init_centroid[:, begin:end] / view_weight[i])
                begin = end

            adj_glo=get_masked_adjacency_matrix(adj_glo,k=self._config['topk'])
            return adj_glo, u_glo_list, s_glo.detach(), p_glo, y_pred, h_glo


