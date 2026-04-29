"""
投票决策层 —— 模拟生物神经网络的群体决策机制

架构:
  1000 个神经元中，最后 100 个 (ID 900-999) 为输出层
  每个输出神经元独立投票 → 100 个投票者 → 多数获胜

核心假设:
  每个输出神经元在学习阶段记住了"每个数字应该让我发放多少次"
  测试时，将自己的实际发放次数与记忆对比，投票给最接近的数字

运行方式:
    python vote_classifier.py                          # 快速验证
    python vote_classifier.py --full                   # 完整测试 (3000/1000)
    python vote_classifier.py --dataset fashion        # 指定数据集
    python vote_classifier.py --n-output 200           # 自定义输出神经元数
"""

import sys, os, time, json, argparse
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpikingNetwork


class VotingOutputLayer:
    """
    100 个输出神经元的投票决策层

    训练:
        对每个输出神经元 j，计算它在每个数字下的平均发放次数 μ[j][k]
        μ[j][k] = mean(spike_counts[j] | label == k)

    推理:
        新图像到来 → 输出神经元 j 发放 counts[j] 次
        每个神经元投票: 离哪个 μ[j][k] 最近就投给谁
        100 个投票 → 多数获胜
    """

    def __init__(self, n_output=100, n_classes=10):
        self.n_output = n_output
        self.n_classes = n_classes
        self.mu = None

    def fit(self, spike_counts, labels):
        output_counts = spike_counts[:, -self.n_output:]

        self.mu = np.zeros((self.n_output, self.n_classes))
        for k in range(self.n_classes):
            mask = labels == k
            if mask.sum() > 0:
                self.mu[:, k] = output_counts[mask].mean(axis=0)

        return self

    def predict(self, spike_counts):
        output_counts = spike_counts[:, -self.n_output:]
        n = len(output_counts)
        all_votes = np.zeros((n, self.n_output), dtype=np.int32)
        for j in range(self.n_output):
            all_votes[:, j] = np.argmin(
                np.abs(output_counts[:, j:j+1] - self.mu[j:j+1, :]), axis=1
            )
        predictions = np.zeros(n, dtype=np.int32)
        for i in range(n):
            predictions[i] = Counter(all_votes[i]).most_common(1)[0][0]
        return predictions

    def predict_single(self, spike_counts_1d):
        oc = spike_counts_1d[-self.n_output:]
        votes = [np.argmin(np.abs(oc[j] - self.mu[j, :])) for j in range(self.n_output)]
        vote_counts = Counter(votes)
        return vote_counts.most_common(1)[0][0], dict(vote_counts)


def load_data(dataset, n_train, n_test):
    import torchvision, torchvision.transforms as transforms
    tf = transforms.Compose([transforms.ToTensor(), transforms.Grayscale()])
    map_ = {
        'mnist': torchvision.datasets.MNIST,
        'fashion': torchvision.datasets.FashionMNIST,
        'emnist': torchvision.datasets.EMNIST,
    }
    kwargs = {'root': './data', 'transform': tf, 'download': True}
    if dataset == 'emnist':
        kwargs['split'] = 'balanced'
    tr = map_[dataset](train=True, **kwargs)
    te = map_[dataset](train=False, **kwargs)
    x_tr = np.array([img.numpy().squeeze() for img, _ in tr]).astype(np.float32)[:n_train]
    y_tr = np.array([l for _, l in tr])[:n_train]
    x_te = np.array([img.numpy().squeeze() for img, _ in te]).astype(np.float32)[:n_test]
    y_te = np.array([l for _, l in te])[:n_test]
    return (x_tr, y_tr), (x_te, y_te)


def quick_test():
    print("=" * 50)
    print("  投票决策快速验证")
    print("=" * 50)

    net = SpikingNetwork(grid_size=28, seed=42, output_layer_size=100)
    print(f"  神经元: {net.n_neurons} | 输出层: {net.output_start}~{net.n_neurons-1} ({net.output_layer_size}个)")
    print(f"  隐藏突触: {net.n_synapses} (输出神经元无出向连接)")

    (x_train, y_train), (x_test, y_test) = load_data('fashion', 500, 200)
    n_classes = len(np.unique(y_train))

    print(f"\n编码训练集 {len(x_train)} 张...")
    train_counts = np.zeros((len(x_train), net.n_neurons), dtype=np.int32)
    for i in range(len(x_train)):
        _, c = net.simulate_with_counts(x_train[i], T_sim=30)
        train_counts[i] = c

    voter = VotingOutputLayer(n_output=100, n_classes=n_classes)
    voter.fit(train_counts, y_train)
    train_acc = (voter.predict(train_counts) == y_train).mean()
    print(f"训练准确率: {train_acc:.4f}")

    print(f"测试 {len(x_test)} 张...")
    correct = 0
    for i in range(len(x_test)):
        _, c = net.simulate_with_counts(x_test[i], T_sim=30)
        pred, _ = voter.predict_single(c)
        correct += (pred == y_test[i])
    test_acc = correct / len(x_test)
    print(f"测试准确率: {test_acc:.4f}")

    # 样本投票分解
    print(f"\n单样本投票分解:")
    _, c = net.simulate_with_counts(x_test[0], T_sim=30)
    pred, vd = voter.predict_single(c)
    print(f"  真实标签: {y_test[0]}, 投票预测: {pred}")
    print(f"  投票分布: {dict(sorted(vd.items()))}")
    print(f"  输出神经元发放范围: [{c[-100:].min()}, {c[-100:].max()}]")

    return test_acc


def evaluate_voting(n_train=3000, n_test=1000, dataset='fashion', n_output=100, T_sim=50):
    print("=" * 60)
    print(f"  投票决策测试 | {dataset}")
    print(f"  输出神经元: {n_output} | 隐藏神经元: {1000-n_output} | T_sim={T_sim}")
    print(f"  训练: {n_train} | 测试: {n_test}")
    print("=" * 60)

    net = SpikingNetwork(grid_size=28, seed=42, output_layer_size=n_output)
    (x_train, y_train), (x_test, y_test) = load_data(dataset, n_train, n_test)
    n_classes = len(np.unique(y_train))
    print(f"  网络: {net.n_neurons} 神经元, {net.n_synapses} 突触")

    t0 = time.time()
    train_counts = np.zeros((n_train, net.n_neurons), dtype=np.int32)
    for i in range(n_train):
        _, c = net.simulate_with_counts(x_train[i], T_sim=T_sim)
        train_counts[i] = c
        if (i+1) % 500 == 0:
            print(f"  编码训练: {i+1}/{n_train}", flush=True)
    t1 = time.time()
    print(f"  编码训练: {t1-t0:.1f}s ({n_train/(t1-t0):.1f} img/s)")

    voter = VotingOutputLayer(n_output=n_output, n_classes=n_classes)
    voter.fit(train_counts, y_train)
    train_acc = (voter.predict(train_counts) == y_train).mean()

    t0 = time.time()
    test_pred = np.zeros(n_test, dtype=np.int32)
    all_vote_dicts = []
    for i in range(n_test):
        _, c = net.simulate_with_counts(x_test[i], T_sim=T_sim)
        pred, vd = voter.predict_single(c)
        test_pred[i] = pred
        all_vote_dicts.append(vd)
        if (i+1) % 500 == 0:
            print(f"  测试+投票: {i+1}/{n_test}", flush=True)
    t1 = time.time()
    test_acc = (test_pred == y_test).mean()
    print(f"  测试+投票: {t1-t0:.1f}s")

    avg_winner = np.mean([max(v.values())/sum(v.values())*100 for v in all_vote_dicts])
    avg_classes = np.mean([len(v) for v in all_vote_dicts])

    print(f"\n  训练准确率: {train_acc:.4f}")
    print(f"  测试准确率: {test_acc:.4f}")
    print(f"  平均胜者得票率: {avg_winner:.1f}%")
    print(f"  每样本覆盖类别: {avg_classes:.1f}")

    result = {
        'dataset': dataset, 'method': f'voting_{n_output}_neurons',
        'n_train': n_train, 'n_test': n_test,
        'train_acc': float(train_acc), 'test_acc': float(test_acc),
        'avg_winner_pct': float(avg_winner),
    }
    with open('voting_result.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n  结果已保存: voting_result.json")
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--dataset', default='fashion')
    parser.add_argument('--n-output', type=int, default=100)
    args = parser.parse_args()

    if args.full:
        evaluate_voting(n_train=3000, n_test=1000, dataset=args.dataset, n_output=args.n_output)
    else:
        quick_test()
