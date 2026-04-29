"""
消融实验脚本 - 用于论文结果报告

分析各组件贡献:
  1. 延迟 (v → ∞, 延迟≈1)
  2. 阈值学习 (η=0, T 固定)
  3. 随机门控 (T_init=0, 全部通过)
  4. 连接密度 (K=3 vs K=30)
  5. 输入编码 (二值 vs 连续)
  6. 特征类型 (纯SNN vs SNN+像素)
  7. 不同随机种子 (评估稳定性)
"""

import sys
import json
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from config import Config
from model import SpikingNetwork
from utils import load_mnist


def run_single(config, n_train=20000, n_test=5000, verbose=False):
    if verbose:
        print(f"\n实验: {config['name']}", flush=True)

    np.random.seed(config.get('seed', 42))
    (x_train, y_train), (x_test, y_test) = load_mnist()

    net = SpikingNetwork(
        n_neurons=config.get('n_neurons', 1000),
        n_connections=config.get('K', 10),
        gamma=config.get('gamma', 0.9),
        beta=config.get('beta', 2.0),
        R=config.get('R', 0.5),
        eta=config.get('eta', 0.05),
        v=config.get('v', 2.0),
        w=config.get('w', 0.1),
        T_init=config.get('T_init', 0.5),
    )

    use_cont = config.get('use_continuous', True)
    ret_pix = config.get('return_pixel', True)

    t0 = time.time()
    train_feat = net.encode_dataset(
        x_train, T_sim=50, subset=n_train, verbose=verbose,
        use_continuous_input=use_cont,
        return_pixel_features=ret_pix,
        normalize_per_image=True,
    )
    test_feat = net.encode_dataset(
        x_test, T_sim=50, subset=n_test, verbose=False,
        use_continuous_input=use_cont,
        return_pixel_features=ret_pix,
        normalize_per_image=True,
    )
    encode_time = time.time() - t0

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_feat)
    X_test = scaler.transform(test_feat)

    clf = LogisticRegression(
        max_iter=2000, multi_class='multinomial',
        solver='lbfgs', n_jobs=1, random_state=42, C=1.0,
    )
    t0 = time.time()
    clf.fit(X_train, y_train[:n_train])
    train_time = time.time() - t0

    train_acc = accuracy_score(y_train[:n_train], clf.predict(X_train))
    test_acc = accuracy_score(y_test[:n_test], clf.predict(X_test))

    if verbose:
        print(f"  训练准确率: {train_acc:.4f} | 测试准确率: {test_acc:.4f}")

    return {
        'name': config['name'],
        'test_acc': float(test_acc),
        'train_acc': float(train_acc),
        'encode_time_s': float(encode_time),
        'train_time_s': float(train_time),
        'config': {k: v for k, v in config.items() if k != 'name'},
    }


def main():
    cfg = Config()
    n_train = cfg.N_TRAIN
    n_test = cfg.N_TEST

    base = {
        'v': 2.0, 'eta': 0.05, 'T_init': 0.5, 'K': 10,
        'use_continuous': True, 'return_pixel': True,
    }

    experiments = [
        {**base, 'name': '完整模型'},
        {**base, 'name': '无延迟', 'v': 1e6},
        {**base, 'name': '无阈值学习', 'eta': 0.0},
        {**base, 'name': '无随机门控', 'T_init': 0.0},
        {**base, 'name': '稀疏连接', 'K': 3},
        {**base, 'name': '密集连接', 'K': 30},
        {**base, 'name': '二值输入', 'use_continuous': False},
        {**base, 'name': '纯SNN特征', 'return_pixel': False},
    ]

    seed_variants = [
        {**base, 'name': f'种子{seed}', 'seed': seed}
        for seed in [42, 123, 456, 789, 111]
    ]

    all_results = []

    print("=" * 60)
    print("SNN 消融实验")
    print(f"训练: {n_train}, 测试: {n_test}")
    print("=" * 60)

    for config in experiments:
        result = run_single(config, n_train, n_test, verbose=True)
        all_results.append(result)

    print("\n" + "=" * 60)
    print("消融实验结果汇总")
    print("=" * 60)
    print(f"{'实验名称':<16} {'测试准确率':<12} {'编码时间':<12}")
    print("-" * 40)
    for r in all_results:
        print(f"{r['name']:<16} {r['test_acc']:.4f}       {r['encode_time_s']:.0f}s")

    print("\n" + "=" * 60)
    print("随机种子稳定性测试 (5 runs)")
    print("=" * 60)

    seed_results = []
    for config in seed_variants:
        result = run_single(config, n_train, n_test, verbose=False)
        seed_results.append(result['test_acc'])
        print(f"  种子 {config['seed']}: {result['test_acc']:.4f}")

    mean_acc = np.mean(seed_results)
    std_acc = np.std(seed_results)
    print(f"\n  均值: {mean_acc:.4f} ± {std_acc:.4f}")

    # Save results to JSON
    summary = {
        'ablation': all_results,
        'seed_stability': {
            'seeds': [c['seed'] for c in seed_variants],
            'accuracies': seed_results,
            'mean': float(mean_acc),
            'std': float(std_acc),
        },
    }

    with open('paper_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n结果已保存到 paper_results.json")


if __name__ == '__main__':
    main()
