"""
基于空间延迟与随机门控的脉冲神经网络 - MNIST 手写数字识别

运行方式:
    python run.py                    # 默认训练 (20000 训练 / 5000 测试)
    python run.py --full             # 全量训练 (60000 训练 / 10000 测试)
    python run.py --quick            # 快速验证 (1000 训练 / 500 测试)
    python run.py --T_sim 30         # 自定义仿真步数
    python run.py --binary-input     # 使用二值阈值输入
    python run.py --snn-only         # 仅使用 SNN 特征 (不含像素特征)
    python run.py --seed 123         # 自定义随机种子
"""

import sys
import numpy as np
from config import Config
from train import train


def main():
    cfg = Config()

    args = sys.argv[1:]

    if '--full' in args:
        cfg.N_TRAIN = 60000
        cfg.N_TEST = 10000
    elif '--quick' in args:
        cfg.N_TRAIN = 1000
        cfg.N_TEST = 500
    else:
        cfg.N_TRAIN = 20000
        cfg.N_TEST = 5000

    for i, arg in enumerate(args):
        if arg.startswith('--T_sim'):
            cfg.T_SIM = int(args[i + 1])
        if arg.startswith('--seed'):
            cfg.SEED = int(args[i + 1])

    if '--binary-input' in args:
        cfg.USE_CONTINUOUS_INPUT = False
        print("[配置] 使用二值阈值输入")

    if '--snn-only' in args:
        cfg.RETURN_PIXEL_FEATURES = False
        print("[配置] 仅使用 SNN 状态积分特征 (不含像素值)")

    print(f"[配置] 训练集: {cfg.N_TRAIN}, 测试集: {cfg.N_TEST}")
    print(f"[配置] T_sim={cfg.T_SIM}, 输入类型={'连续' if cfg.USE_CONTINUOUS_INPUT else '二值'}")
    print(f"[配置] 特征类型={'SNN+PIX(2000D)' if cfg.RETURN_PIXEL_FEATURES else 'SNN(1000D)'}")
    print(f"[配置] 随机种子: {cfg.SEED}")

    test_acc = train(
        n_train=cfg.N_TRAIN,
        n_test=cfg.N_TEST,
        use_continuous_input=cfg.USE_CONTINUOUS_INPUT,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
        normalize_per_image=cfg.NORMALIZE_PER_IMAGE,
        T_sim=cfg.T_SIM,
    )

    print(f"\n{'=' * 60}")
    print(f"最终测试集准确率: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"{'=' * 60}")

    return test_acc


if __name__ == '__main__':
    main()
