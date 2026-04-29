"""
投票决策层 —— 循环训练版

核心改进（相比 vote_classifier.py）:
  1. 网络只构建一次，T 值跨轮次持续演化
  2. 每轮用累积的 T 重新编码训练集，更新投票分类器
  3. 监控准确率随轮次的变化，自动输出收敛图表

运行方式:
    python vote_loop_train.py                          # 持续训练直到 Ctrl+C
    python vote_loop_train.py --epochs 20              # 固定 20 轮
    python vote_loop_train.py --quick                  # 快速 (500/200, T_sim=20)
    python vote_loop_train.py --dataset mnist          # 指定数据集
    python vote_loop_train.py --n-output 100           # 输出神经元数
"""

import sys, os, time, json, signal, argparse
import numpy as np
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpikingNetwork

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
running = True

history = {
    'epoch': [],
    'train_acc': [],
    'test_acc': [],
    'T_mean': [],
    'T_std': [],
    'output_spike_mean': [],
    'output_spike_std': [],
    'winner_pct': [],
}


def signal_handler(sig, frame):
    global running
    if running:
        print("\n\n" + "!" * 60)
        print("  收到停止信号，正在生成结果图表...")
        print("!" * 60 + "\n")
        running = False


class VotingOutputLayer:
    def __init__(self, n_output=100, n_classes=10, n_neurons=1000):
        self.n_output = n_output
        self.n_classes = n_classes
        self.n_neurons = n_neurons
        self.output_start = n_neurons - n_output
        self.mu = None

    def _get_output_features(self, features):
        """提取输出神经元的 100D 状态积分特征"""
        return features[:, self.output_start:self.n_neurons]  # (N, n_output)

    def fit(self, features, labels):
        oc = self._get_output_features(features)
        self.mu = np.zeros((oc.shape[1], self.n_classes))
        for k in range(self.n_classes):
            mask = labels == k
            if mask.sum() > 0:
                self.mu[:, k] = oc[mask].mean(axis=0)
        return self

    def predict_single(self, features_1d):
        oc = self._get_output_features(features_1d.reshape(1, -1)).ravel()
        votes = [np.argmin(np.abs(oc[j] - self.mu[j, :])) for j in range(len(oc))]
        vc = Counter(votes)
        return vc.most_common(1)[0][0], dict(vc)

    def predict(self, features):
        oc = self._get_output_features(features)
        n, d = oc.shape
        av = np.zeros((n, d), dtype=np.int32)
        for j in range(d):
            av[:, j] = np.argmin(np.abs(oc[:, j:j+1] - self.mu[j:j+1, :]), axis=1)
        pred = np.zeros(n, dtype=np.int32)
        for i in range(n):
            pred[i] = Counter(av[i]).most_common(1)[0][0]
        return pred


def plot_results():
    if len(history['epoch']) == 0:
        return
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Voting SNN - Loop Training Metrics', fontsize=16, fontweight='bold')

    ax = axes[0, 0]
    ax.plot(history['epoch'], history['train_acc'], 'b-o', ms=4, label='Train')
    ax.plot(history['epoch'], history['test_acc'], 'r-s', ms=4, label='Test')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy over Epochs')
    ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1.05)

    ax = axes[0, 1]
    ax.plot(history['epoch'], history['T_mean'], color='orange', marker='o', ms=4, label='T mean')
    ax.fill_between(history['epoch'],
                     np.array(history['T_mean']) - np.array(history['T_std']),
                     np.array(history['T_mean']) + np.array(history['T_std']),
                     alpha=0.2, color='orange')
    ax.axhline(y=0.5, color='gray', ls='--', alpha=0.5, label='Init T=0.5')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Synaptic T')
    ax.set_title('Threshold T Evolution')
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(history['epoch'], history['output_spike_mean'], 'g-o', ms=4, label='Mean spikes')
    ax.plot(history['epoch'], history['output_spike_std'], 'm-s', ms=4, label='Std spikes')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Spike Count')
    ax.set_title('Output Neuron Spike Stats')
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(history['epoch'], history['winner_pct'], 'c-o', ms=4)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Winner vote %')
    ax.set_title('Winner Vote Share')
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.axis('off')
    best_idx = np.argmax(history['test_acc'])
    last5 = np.mean(history['test_acc'][-5:]) if len(history['test_acc']) >= 5 else 0
    txt = (
        "=== SUMMARY ===\n\n"
        f"Total epochs: {len(history['epoch'])}\n"
        f"Best test acc: {max(history['test_acc']):.4f}  (epoch {history['epoch'][best_idx]})\n"
        f"Final test acc: {history['test_acc'][-1]:.4f}\n"
        f"Last 5 avg: {last5:.4f}\n\n"
        f"Final T: {history['T_mean'][-1]:.4f}+-{history['T_std'][-1]:.4f}\n"
        f"Output spikes: {history['output_spike_mean'][-1]:.1f}+-{history['output_spike_std'][-1]:.1f}"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.set_title('Results Summary')

    ax = axes[1, 2]
    if len(history['epoch']) >= 3:
        z = np.polyfit(history['epoch'], history['test_acc'], 1)
        ax.plot(history['epoch'], [z[0]*e + z[1] for e in history['epoch']],
                'r--', label=f'Trend (slope={z[0]:.5f})')
        ax.plot(history['epoch'], history['test_acc'], 'rs-', ms=3, alpha=0.5)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Test Acc')
        ax.set_title('Convergence Trend')
        ax.legend(); ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Need >=3 epochs', ha='center', va='center')
        ax.set_title('Convergence Trend')

    plt.tight_layout()
    fig.subplots_adjust(top=0.93)
    plt.savefig(os.path.join(_SCRIPT_DIR, 'voting_loop_results.png'), dpi=150, bbox_inches='tight')
    print(f"\n  图表已保存: voting_loop_results.png")
    plt.close(fig)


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


def main():
    global running

    signal.signal(signal.SIGINT, signal_handler)

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=None,
                        help='固定轮次，不设置则无限训练直到 Ctrl+C')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--dataset', default='fashion')
    parser.add_argument('--n-output', type=int, default=100)
    parser.add_argument('--T-sim', type=int, default=30)
    args = parser.parse_args()

    if args.quick:
        n_train, n_test = 500, 200
    else:
        n_train, n_test = 2000, 500

    dataset = args.dataset
    n_output = args.n_output
    T_sim = args.T_sim
    max_epochs = args.epochs

    print("=" * 60)
    print("  Voting SNN - Loop Training")
    print("=" * 60)
    print(f"  Dataset: {dataset}")
    print(f"  Neurons: 1000 (output: {n_output}, hidden: {1000-n_output})")
    print(f"  T_sim: {T_sim}")
    print(f"  Train: {n_train} | Test: {n_test}")
    if max_epochs:
        print(f"  Max epochs: {max_epochs}")
    else:
        print(f"  Infinite (Ctrl+C to stop)")
    print("=" * 60)

    # 只构建一次网络！T 值跨轮次演化
    net = SpikingNetwork(grid_size=28, seed=42, output_layer_size=n_output)
    print(f"  Synapses: {net.n_synapses} (output neurons have no outgoing connections)")

    (x_train, y_train), (x_test, y_test) = load_data(dataset, n_train, n_test)
    n_classes = len(np.unique(y_train))

    epoch = 0
    t_start = time.time()

    while running:
        if max_epochs and epoch >= max_epochs:
            print(f"\nReached {max_epochs} epochs")
            running = False
            break

        epoch += 1
        verbose = (epoch % 5 == 0 or epoch <= 3)

        if verbose:
            print(f"\n{'─'*50}")
            print(f"  Epoch {epoch}")
            print(f"{'─'*50}")

        # --- 编码训练集（网络 T 持续演化） ---
        # 每张图像仿真多次，取平均以降低随机发放的噪声
        n_ensemble = 3
        train_counts = np.zeros((n_train, net.n_neurons), dtype=np.float32)
        for i in range(n_train):
            si_sum = np.zeros(net.n_neurons, dtype=np.float64)
            for _ in range(n_ensemble):
                si, _ = net.simulate_with_counts(x_train[i], T_sim=T_sim)
                si_sum += si.astype(np.float64)
            train_counts[i] = (si_sum / n_ensemble).astype(np.float32)
            if verbose and (i + 1) % 500 == 0:
                print(f"    encoding train: {i+1}/{n_train}", flush=True)

        # --- 训练投票分类器 ---
        voter = VotingOutputLayer(n_output=n_output, n_classes=n_classes, n_neurons=net.n_neurons)
        voter.fit(train_counts, y_train)

        # --- 编码测试集 ---
        test_counts = np.zeros((n_test, net.n_neurons), dtype=np.float32)
        for i in range(n_test):
            si_sum = np.zeros(net.n_neurons, dtype=np.float64)
            for _ in range(n_ensemble):
                si, _ = net.simulate_with_counts(x_test[i], T_sim=T_sim)
                si_sum += si.astype(np.float64)
            test_counts[i] = (si_sum / n_ensemble).astype(np.float32)
            if verbose and (i + 1) % 500 == 0:
                print(f"    encoding test: {i+1}/{n_test}", flush=True)

        # --- 评估 ---
        train_pred = voter.predict(train_counts)
        test_pred = voter.predict(test_counts)
        train_acc = (train_pred == y_train).mean()
        test_acc = (test_pred == y_test).mean()

        # 投票分析
        vote_dicts = []
        for i in range(min(100, n_test)):
            _, vd = voter.predict_single(test_counts[i])
            vote_dicts.append(vd)
        avg_winner = np.mean([max(v.values())/sum(v.values())*100 for v in vote_dicts])

        # 输出层发放统计
        oc_feat = voter._get_output_features(test_counts)
        spike_mean = oc_feat.mean()
        spike_std = oc_feat.std()

        history['epoch'].append(epoch)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['T_mean'].append(float(net.syn_T.mean()))
        history['T_std'].append(float(net.syn_T.std()))
        history['output_spike_mean'].append(float(spike_mean))
        history['output_spike_std'].append(float(spike_std))
        history['winner_pct'].append(float(avg_winner))

        # --- 投票层学习：误差驱动 mu 微调 ---
        train_pred_full = voter.predict(train_counts)
        error_mask = train_pred_full != y_train
        n_error = error_mask.sum()
        if n_error > 0:
            error_idx = np.where(error_mask)[0]
            oc_train = voter._get_output_features(train_counts)
            lr_mu = 0.05
            for idx in error_idx[:100]:
                y_true = y_train[idx]
                actual = oc_train[idx]
                voter.mu[:, y_true] += lr_mu * (actual - voter.mu[:, y_true])

        elapsed = time.time() - t_start
        eta = (elapsed / epoch) * (max_epochs - epoch) if max_epochs else 0
        print(f"  Epoch {epoch:3d} | "
              f"Train: {train_acc:.4f} | "
              f"Test: {test_acc:.4f} | "
              f"T: {net.syn_T.mean():.3f}+-{net.syn_T.std():.3f} | "
              f"Winner: {avg_winner:.0f}% | "
              f"Time: {elapsed:.0f}s", flush=True)

        if epoch % 5 == 0:
            plot_results()

    # --- 停止后 ---
    print("\nGenerating final charts...")
    plot_results()

    # 保存结果
    result = {
        'dataset': dataset,
        'n_output': n_output,
        'T_sim': T_sim,
        'n_train': n_train,
        'n_test': n_test,
        'total_epochs': epoch,
        'best_test_acc': float(max(history['test_acc'])),
        'final_test_acc': float(history['test_acc'][-1]),
        'final_train_acc': float(history['train_acc'][-1]),
        'final_T_mean': float(history['T_mean'][-1]),
    }
    with open('vote_loop_result.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(f"  结果已保存: vote_loop_result.json")

    # 汇总
    best_idx = np.argmax(history['test_acc'])
    print(f"\n{'='*60}")
    print(f"  Best test acc: {max(history['test_acc']):.4f} (epoch {history['epoch'][best_idx]})")
    print(f"  Final test acc: {history['test_acc'][-1]:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
