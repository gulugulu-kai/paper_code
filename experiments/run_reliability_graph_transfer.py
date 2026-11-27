# -*- coding: utf-8 -*-
"""对照固定融合与可靠性图迁移；每次运行保存 JSON 和原始日志。"""
import argparse
import collections
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import get_config
from models.FIMCFG import FIMCFG
from utils.datasets import load_data
from utils.util import get_device, get_mask, setup_seed


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rounds = {}
        self.sparsity = []
        self.graph_consistency = None
        self.weighted_kl = []

    def emit(self, record):
        msg = record.getMessage()
        m = re.search(r'communication (\d+) scores: (\{.*\})', msg)
        if m:
            score_text = m.group(2)
            scores = {}
            for key in ('accuracy', 'NMI', 'ARI'):
                value = re.search(r"['\"]" + key + r"['\"]:\s*(?:np\.float64\()?([-+0-9.eE]+)", score_text)
                if value is None:
                    raise ValueError(f'无法从评估日志解析 {key}: {score_text}')
                scores[key] = float(value.group(1))
            self.rounds[int(m.group(1))] = scores
        m = re.search(r'客户端 (\d+) 融合图最大非零邻居数=(\d+)；缺失行与全局图一致=(True|False)', msg)
        if m:
            self.sparsity.append({'client': int(m.group(1)), 'max_neighbors': int(m.group(2)),
                                  'missing_rows_match_expected': m.group(3) == 'True'})
        m = re.search(r'graph consistency scores: (\[.*?\]); weights: (\[.*?\])', msg)
        if m:
            self.graph_consistency = {
                'scores': [float(x) for x in re.findall(r'[-+0-9.eE]+', m.group(1))],
                'weights': [float(x) for x in re.findall(r'[-+0-9.eE]+', m.group(2))],
            }
        m = re.search(r'客户端 (\d+) 加权KL统计：loss=([-+0-9.eE]+)，样本权重均值=([-+0-9.eE]+)，标签置信度均值=([-+0-9.eE]+)，图行可靠性均值=([-+0-9.eE]+)', msg)
        if m:
            self.weighted_kl.append({
                'client': int(m.group(1)), 'loss': float(m.group(2)),
                'weight_mean': float(m.group(3)), 'label_confidence_mean': float(m.group(4)),
                'graph_row_reliability_mean': float(m.group(5)),
            })


def weighted_purity(graph, labels, rows):
    """仅用真标签评估同类边权占比，不参与训练。"""
    same = torch.as_tensor(labels, device=graph.device).reshape(-1, 1)
    same = (same == same.T).float()
    if not bool(rows.any()):
        return None
    chosen = graph[rows]
    mass = chosen.sum().item()
    return float((chosen * same[rows]).sum().item() / mass) if mass > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['fixed', 'reliable'], required=True)
    parser.add_argument('--dataset', choices=['100Leaves', 'Scene-15', 'Handwritten'], default='100Leaves')
    parser.add_argument('--missing-rate', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--pretrain-epochs', type=int, default=200)
    parser.add_argument('--local-epochs', type=int, default=200)
    parser.add_argument('--communications', type=int, default=3)
    parser.add_argument('--no-attention', action='store_true', help='用 RBF 局部图与全局图融合，不使用注意力建图')
    args = parser.parse_args()
    dataset_flag = {'100Leaves': 0, 'Scene-15': 1, 'Handwritten': 2}[args.dataset]
    config = get_config(dataset_flag)
    config['missing_rate'] = args.missing_rate
    config['training']['data_seed'] = args.seed
    config['training']['pretrain_epoch'] = args.pretrain_epochs
    config['training']['epoch'] = args.local_epochs
    config['training']['communication'] = args.communications
    config['training']['reliability_enabled'] = args.mode == 'reliable'
    config['training']['use_attention_graph'] = not args.no_attention
    config['training']['graph_aggregation'] = 'silhouette'
    config['training']['reliability_weighted_kl'] = True
    device = get_device()
    if device.type != 'cuda':
        raise RuntimeError('实验要求 CUDA GPU')
    graph_tag = 'rbf_silhouette_weightedkl' if args.no_attention else 'attn_silhouette_weightedkl'
    stem = f"{args.dataset.lower().replace('-', '')}_{args.mode}_{graph_tag}_missing{str(args.missing_rate).replace('.', 'p')}_seed{args.seed}_p{args.pretrain_epochs}_e{args.local_epochs}_c{args.communications}"
    (ROOT / 'logs').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    log_path = ROOT / 'logs' / f'{stem}.log'
    result_path = ROOT / 'results' / f'{stem}.json'
    logger = logging.getLogger('reliability_graph_transfer')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(file_handler)
    capture = Capture()
    logger.addHandler(capture)
    logger.info('实验完整配置：%s', json.dumps(config, ensure_ascii=False))
    logger.info('模型文件位置：%s', sys.modules[FIMCFG.__module__].__file__)
    X_list, Y_list = load_data(config, train_dir=False)
    setup_seed(42)
    mask_np = get_mask(len(X_list[0]), args.missing_rate, config['view_num'])
    X_train = [torch.from_numpy(np.multiply(x, mask_np[:, i][:, None])).float().to(device)
               for i, x in enumerate(X_list)]
    mask = torch.from_numpy(mask_np).long().to(device)
    setup_seed(args.seed)
    model = FIMCFG(config).to(device)
    start = time.perf_counter()
    acc, nmi, ari = model.run_train(X_train, Y_list, mask, logger,
                                    collections.defaultdict(list), device)
    elapsed = time.perf_counter() - start
    baseline_purity = []
    reliable_purity = []
    with torch.no_grad():
        for i in range(config['view_num']):
            missing = ~mask[:, i].bool()
            baseline_purity.append(weighted_purity(model.adj_glo, Y_list[0], missing))
            weighted = model.client_list[i]._build_reliable_global(model.adj_glo, model.graph_confidence)
            reliable_purity.append(weighted_purity(weighted, Y_list[0], missing))
    result = {
        'config': config,
        'model_file': str(Path(sys.modules[FIMCFG.__module__].__file__).resolve()),
        'mode': args.mode, 'dataset': config['dataset'], 'missing_rate': args.missing_rate,
        'graph_construction': 'RBF' if args.no_attention else 'multi_head_attention',
        'graph_aggregation': 'silhouette',
        'kl_objective': 'graph_reliability_and_pseudo_label_confidence_weighted_kl',
        'seed': args.seed, 'mask_seed': 42, 'device': str(device),
        'pretrain_epochs': args.pretrain_epochs, 'local_epochs': args.local_epochs,
        'communications': args.communications, 'ACC': float(acc), 'NMI': float(nmi), 'ARI': float(ari),
        'rounds': capture.rounds, 'sparsity': capture.sparsity,
        'graph_consistency': capture.graph_consistency,
        'weighted_kl_stats': capture.weighted_kl,
        'graph_purity_missing_rows_original': baseline_purity,
        'graph_purity_missing_rows_reweighted': reliable_purity,
        'confidence_mean': float(model.graph_confidence.mean().item()),
        'elapsed_seconds': round(elapsed, 2), 'log': str(log_path.relative_to(ROOT)),
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'result': str(result_path), 'ACC': acc, 'NMI': nmi, 'ARI': ari,
                      'elapsed_seconds': result['elapsed_seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
