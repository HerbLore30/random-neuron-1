import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from config import Config
from model import SpikingNetwork
from utils import load_mnist

cfg = Config()


def evaluate(n_train=None, n_test=None):
    if n_train is not None:
        cfg.N_TRAIN = n_train
    if n_test is not None:
        cfg.N_TEST = n_test

    from train import train
    test_acc, (scaler, clf, network) = train(
        n_train=cfg.N_TRAIN, n_test=cfg.N_TEST, return_classifier=True,
        use_continuous_input=cfg.USE_CONTINUOUS_INPUT,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
        normalize_per_image=cfg.NORMALIZE_PER_IMAGE,
    )

    print("\n" + "=" * 60)
    print("详细评估报告")
    print("=" * 60)

    (x_train, y_train), (x_test, y_test) = load_mnist()

    train_feat = network.encode_dataset(
        x_train, subset=cfg.N_TRAIN, verbose=False,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
    )
    test_feat = network.encode_dataset(
        x_test, subset=cfg.N_TEST, verbose=False,
        return_pixel_features=cfg.RETURN_PIXEL_FEATURES,
    )

    X_train_scaled = scaler.transform(train_feat)
    X_test_scaled = scaler.transform(test_feat)

    y_pred_train = clf.predict(X_train_scaled)
    y_pred_test = clf.predict(X_test_scaled)

    print(f"\n训练集 ({cfg.N_TRAIN} 张):")
    print(f"  准确率: {accuracy_score(y_train[:cfg.N_TRAIN], y_pred_train):.4f}")

    print(f"\n测试集 ({cfg.N_TEST} 张):")
    print(f"  准确率: {accuracy_score(y_test[:cfg.N_TEST], y_pred_test):.4f}")

    print("\n混淆矩阵:")
    cm = confusion_matrix(y_test[:cfg.N_TEST], y_pred_test)
    print("      ", end="")
    for d in range(10):
        print(f" pred{d:>2}", end="")
    print()
    for true_d in range(10):
        print(f" true{d}: ", end="")
        for pred_d in range(10):
            print(f" {cm[true_d][pred_d]:5}", end="")
        print()

    print("\n每类指标:")
    print(classification_report(
        y_test[:cfg.N_TEST], y_pred_test,
        target_names=[f"数字{i}" for i in range(10)]
    ))

    cm_diag = cm.diagonal() / cm.sum(axis=1)
    worst = np.argmin(cm_diag)
    best = np.argmax(cfg.N_TEST)
    print(f"\n最差类别: 数字 {worst} (准确率: {cm_diag[worst]:.2%})")
    print(f"最佳类别: 数字 {best} (准确率: {cm_diag[best]:.2%})")

    return test_acc


def analyze_network():
    print("\n" + "=" * 60)
    print("网络结构分析")
    print("=" * 60)
    network = SpikingNetwork()
    print(f"  神经元数: {network.n_neurons}")
    print(f"  突触数: {network.n_synapses}")
    print(f"  连接/K: {network.n_connections}")
    print(f"  延迟 - 最小值: {network.syn_delay.min()}")
    print(f"  延迟 - 最大值: {network.syn_delay.max()}")
    print(f"  延迟 - 均值: {network.syn_delay.mean():.2f}")
    print(f"  延迟 - 标准差: {network.syn_delay.std():.2f}")
    print(f"  最大延迟: {network.max_delay}")
    print(f"  位置范围: [{network.positions.min():.1f}, {network.positions.max():.1f}]")
    return network


if __name__ == '__main__':
    analyze_network()
    evaluate(n_train=2000, n_test=500)
