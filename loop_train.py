"""
循环训练脚本：持续运行直到 Ctrl+C 停止，自动输出所有关键指标图表

运行方式:
    python loop_train.py                          # 持续运行直到 Ctrl+C
    python loop_train.py --rounds 20              # 跑固定 20 轮后自动停止
    python loop_train.py --quick                  # 快速模式 (500 训练 / 200 测试)
    python loop_train.py --quick --rounds 10      # 快速跑 10 轮
    python loop_train.py --interval 5             # 每 5 轮显示一次详细输出
"""

import sys
import os
import time
import signal
import json
import platform
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# ---------- 配置中文字体 ----------
_OS = platform.system()
_CJK_FONTS = []
if _OS == 'Windows':
    _CJK_FONTS = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
elif _OS == 'Darwin':
    _CJK_FONTS = ['PingFang SC', 'Heiti SC', 'STHeiti']
else:
    _CJK_FONTS = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']

_cjk_font = None
for _f in _CJK_FONTS:
    try:
        _fp = FontProperties(family=_f)
        if _fp.get_name():
            _cjk_font = _f
            break
    except Exception:
        continue

if _cjk_font:
    plt.rcParams['font.family'] = _cjk_font
else:
    plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from config import Config
from model import SpikingNetwork
from utils import load_mnist

cfg = Config()

# ================================================================
# 全局状态
# ================================================================
running = True

history = {
    'round': [],
    'seed': [],
    'test_acc': [],
    'train_acc': [],
    'f1_macro': [],
    'f1_weighted': [],
    'per_class_acc': [],
    'T_mean': [],
    'T_std': [],
    'T_min': [],
    'T_max': [],
    'encode_time': [],
    'train_time': [],
    'feat_mean': [],
    'feat_std': [],
}


def signal_handler(sig, frame):
    global running
    if running:
        print("\n\n" + "!" * 60)
        print("  收到停止信号，正在整理结果并生成图表...")
        print("!" * 60 + "\n")
        running = False


def run_one_round(round_idx, seed, n_train, n_test, verbose=False):
    np.random.seed(seed)

    if verbose:
        print(f"\n{'─' * 50}")
        print(f"  第 {round_idx} 轮 | 种子: {seed}")
        print(f"{'─' * 50}")

    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_train = x_train[:n_train]
    y_train = y_train[:n_train]
    x_test = x_test[:n_test]
    y_test = y_test[:n_test]

    net = SpikingNetwork(seed=seed)

    t0 = time.time()
    train_feat = net.encode_dataset(
        x_train, T_sim=cfg.T_SIM, verbose=verbose,
        use_continuous_input=cfg.USE_CONTINUOUS_INPUT,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
        normalize_per_image=cfg.NORMALIZE_PER_IMAGE,
    )
    test_feat = net.encode_dataset(
        x_test, T_sim=cfg.T_SIM, verbose=False,
        use_continuous_input=cfg.USE_CONTINUOUS_INPUT,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
        normalize_per_image=cfg.NORMALIZE_PER_IMAGE,
    )
    encode_time = time.time() - t0

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_feat)
    X_test = scaler.transform(test_feat)

    clf = LogisticRegression(
        max_iter=cfg.LR_MAX_ITER, multi_class='multinomial',
        solver='lbfgs', n_jobs=1, random_state=seed, C=cfg.LR_C,
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_test)
    per_class = cm.diagonal() / (cm.sum(axis=1) + 1e-10)

    test_acc_val = float(accuracy_score(y_test, y_pred_test))
    train_acc_val = float(accuracy_score(y_train, y_pred_train))

    round_metrics = {
        'round': round_idx,
        'seed': seed,
        'test_acc': test_acc_val,
        'train_acc': train_acc_val,
        'f1_macro': float(f1_score(y_test, y_pred_test, average='macro')),
        'f1_weighted': float(f1_score(y_test, y_pred_test, average='weighted')),
        'per_class_acc': per_class.tolist(),
        'T_mean': float(net.syn_T.mean()),
        'T_std': float(net.syn_T.std()),
        'T_min': float(net.syn_T.min()),
        'T_max': float(net.syn_T.max()),
        'encode_time': encode_time,
        'train_time': train_time,
        'feat_mean': float(train_feat.mean()),
        'feat_std': float(train_feat.std()),
    }

    if verbose:
        print(f"  测试准确率: {round_metrics['test_acc']:.4f} | 训练准确率: {round_metrics['train_acc']:.4f}")
        print(f"  T 均值: {round_metrics['T_mean']:.4f} ± {round_metrics['T_std']:.4f}")

    return round_metrics


def save_history(path=None):
    if path is None:
        path = os.path.join(_SCRIPT_DIR, 'training_history.json')
    serializable = {}
    for k, v in history.items():
        if k == 'per_class_acc':
            serializable[k] = [list(x) for x in v]
        elif isinstance(v, list) and len(v) > 0 and hasattr(v[0], 'tolist'):
            serializable[k] = [float(x) for x in v]
        else:
            serializable[k] = v
    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"  历史数据已保存到: {path}")


def plot_results(save_path=None):
    if save_path is None:
        save_path = os.path.join(_SCRIPT_DIR, 'training_results.png')
    if len(history['round']) == 0:
        print("没有数据可绘图")
        return

    rounds = history['round']
    test_accs = history['test_acc']
    train_accs = history['train_acc']
    f1_macros = history['f1_macro']
    f1_weighteds = history['f1_weighted']
    T_means = history['T_mean']
    T_stds = history['T_std']
    times = history['encode_time']
    per_class = history['per_class_acc']

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('SNN Loop Training - Key Metrics', fontsize=16, fontweight='bold')

    # ----- Panel 1: Accuracy curves -----
    ax = axes[0, 0]
    ax.plot(rounds, train_accs, 'b-o', markersize=4, label='Train Acc', alpha=0.7)
    ax.plot(rounds, test_accs, 'r-s', markersize=4, label='Test Acc', alpha=0.7)
    if len(rounds) >= 3:
        z = np.polyfit(rounds, test_accs, 1)
        p = np.poly1d(z)
        ax.plot(rounds, p(rounds), 'r--', alpha=0.3, label=f'Trend (slope={z[0]:.5f})')
    ax.set_xlabel('Round')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy over Rounds')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # ----- Panel 2: F1 scores -----
    ax = axes[0, 1]
    ax.plot(rounds, f1_macros, 'g-o', markersize=4, label='Macro F1', alpha=0.7)
    ax.plot(rounds, f1_weighteds, 'm-s', markersize=4, label='Weighted F1', alpha=0.7)
    ax.set_xlabel('Round')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score over Rounds')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # ----- Panel 3: Threshold T evolution -----
    ax = axes[0, 2]
    ax.errorbar(rounds, T_means, yerr=T_stds, fmt='o-', color='darkorange',
                 capsize=3, markersize=4, label='T mean +/- std')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Init T=0.5')
    ax.set_xlabel('Round')
    ax.set_ylabel('Synaptic Threshold T')
    ax.set_title('Threshold T Evolution')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # ----- Panel 4: Per-class accuracy (latest round) -----
    ax = axes[1, 0]
    if len(per_class) > 0:
        last_pc = np.array(per_class[-1])
        classes = np.arange(10)
        colors = plt.cm.RdYlGn(last_pc)
        bars = ax.bar(classes, last_pc, color=colors, edgecolor='gray', linewidth=0.5)
        for bar, val in zip(bars, last_pc):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(classes)
        ax.set_xlabel('Digit Class')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'Per-Class Accuracy (Round {rounds[-1]})')
        ax.set_ylim(0, 1.1)
        ax.axhline(y=np.mean(last_pc), color='red', linestyle='--',
                    alpha=0.5, label=f'Mean: {np.mean(last_pc):.3f}')
        ax.legend(fontsize=8)

    # ----- Panel 5: Encoding time trend -----
    ax = axes[1, 1]
    ax.plot(rounds, times, 'c-o', markersize=4, label='Encoding time', alpha=0.7)
    avg_time = np.mean(times)
    ax.axhline(y=avg_time, color='gray', linestyle='--', alpha=0.5,
               label=f'Mean: {avg_time:.1f}s')
    ax.set_xlabel('Round')
    ax.set_ylabel('Time (s)')
    ax.set_title('Encoding Time per Round')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ----- Panel 6: Summary stats -----
    ax = axes[1, 2]
    ax.axis('off')
    best_idx = np.argmax(test_accs)
    last_n = min(5, len(test_accs))
    recent_mean = np.mean(test_accs[-last_n:])
    recent_std = np.std(test_accs[-last_n:])

    info_text = (
        "=== SUMMARY ===\n\n"
        f"Total rounds: {len(rounds)}\n"
        f"Best test acc: {max(test_accs):.4f}\n"
        f"  Round {rounds[best_idx]} (seed {history['seed'][best_idx]})\n"
        f"Final test acc: {test_accs[-1]:.4f}\n"
        f"Last {last_n} rounds: {recent_mean:.4f} +/- {recent_std:.4f}\n\n"
        f"Train set: {cfg.N_TRAIN}\n"
        f"Test set: {cfg.N_TEST}\n"
        f"T_sim: {cfg.T_SIM}\n"
        f"Feature dim: {cfg.N_NEURONS * (2 if cfg.RETURN_PIXEL_FEATURES else 1)}\n\n"
        f"Mean T: {np.mean(T_means):.4f}\n"
        f"Avg encode time: {np.mean(times):.1f}s\n"
    )

    if len(test_accs) >= 10:
        recent = test_accs[-10:]
        if np.std(recent) < 0.005:
            info_text += "\nCONVERGED (last 10 std < 0.005)"
        else:
            info_text += "\nNOT CONVERGED (continue training)"
    else:
        info_text += "\nInsufficient data (need >= 10 rounds)"

    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.set_title('Results Summary')

    plt.tight_layout()
    fig.subplots_adjust(top=0.93)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n  图表已保存到: {save_path}")
    plt.close(fig)


def final_summary():
    if len(history['round']) == 0:
        return
    print(f"\n{'=' * 60}")
    print(f"  Training complete! {len(history['round'])} rounds total")
    best_idx = np.argmax(history['test_acc'])
    print(f"  Best test acc: {max(history['test_acc']):.4f} "
          f"(Round {history['round'][best_idx]}, Seed {history['seed'][best_idx]})")
    last5 = np.mean(history['test_acc'][-5:])
    print(f"  Last 5 round avg: {last5:.4f}")
    print(f"{'=' * 60}")


def main():
    global running

    signal.signal(signal.SIGINT, signal_handler)

    max_rounds = None
    verbose_interval = 1
    n_train = cfg.N_TRAIN
    n_test = cfg.N_TEST

    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == '--quick':
            n_train = 500
            n_test = 200
        if arg == '--interval':
            verbose_interval = int(args[i + 1])
        if arg == '--rounds':
            max_rounds = int(args[i + 1])

    print("=" * 60)
    print("  SNN Loop Training - Press Ctrl+C to stop and plot")
    print("=" * 60)
    print(f"  Train set: {n_train} | Test set: {n_test}")
    print(f"  Feature dim: {cfg.N_NEURONS * (2 if cfg.RETURN_PIXEL_FEATURES else 1)}D")
    if max_rounds:
        print(f"  Target rounds: {max_rounds}")
    print(f"  Verbose every {verbose_interval} round(s)")
    print(f"  Ctrl+C -> save chart to training_results.png")
    print("=" * 60)

    round_idx = 0
    seed = 42

    while running:
        if max_rounds and round_idx >= max_rounds:
            print(f"\nReached {max_rounds} rounds, stopping")
            running = False
            break

        round_idx += 1
        seed = 42 + round_idx
        verbose = (round_idx % verbose_interval == 0)

        try:
            metrics = run_one_round(round_idx, seed, n_train, n_test, verbose=verbose)
        except Exception as e:
            print(f"\n  Round {round_idx} error: {e}")
            import traceback
            traceback.print_exc()
            continue

        for k in history:
            history[k].append(metrics[k])

        if not verbose:
            current = metrics['test_acc']
            window = history['test_acc'][-min(5, len(history['test_acc'])):]
            if len(window) >= 3:
                trend = "↑" if window[-1] > window[0] else ("↓" if window[-1] < window[0] else "→")
            else:
                trend = " "
            print(f"  Round {round_idx:3d} | Seed {seed:3d} | "
                  f"Test: {current:.4f} | T: {metrics['T_mean']:.3f}+-{metrics['T_std']:.3f} {trend}",
                  flush=True)

        if round_idx % 5 == 0:
            save_history()
            plot_results()

    print("\nGenerating final charts...")
    plot_results()
    print("Saving history...")
    save_history()
    final_summary()


if __name__ == '__main__':
    main()
