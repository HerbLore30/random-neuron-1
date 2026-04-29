import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from config import Config
from model import SpikingNetwork
from utils import load_mnist

cfg = Config()


def train(n_train=None, n_test=None, return_classifier=False,
          use_continuous_input=None, return_pixel_features=None,
          normalize_per_image=None, T_sim=None):
    np.random.seed(cfg.SEED)
    _n_train = n_train if n_train is not None else cfg.N_TRAIN
    _n_test = n_test if n_test is not None else cfg.N_TEST
    _use_cont = use_continuous_input if use_continuous_input is not None else cfg.USE_CONTINUOUS_INPUT
    _ret_pix = return_pixel_features if return_pixel_features is not None else cfg.RETURN_PIXEL_FEATURES
    _norm = normalize_per_image if normalize_per_image is not None else cfg.NORMALIZE_PER_IMAGE
    _T_sim = T_sim if T_sim is not None else cfg.T_SIM

    print("=" * 60)
    print("SNN + MNIST 训练脚本")
    print("=" * 60)

    print("\n[1/4] 加载 MNIST 数据...")
    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"  训练集: {x_train.shape}, 测试集: {x_test.shape}")

    print("\n[2/4] 构建脉冲神经网络...")
    print(f"  神经元: {cfg.N_NEURONS}, 连接: {cfg.N_CONNECTIONS}")
    network = SpikingNetwork()
    print(f"  突触数: {network.n_synapses}")
    print(f"  延迟范围: {network.syn_delay.min()}-{network.syn_delay.max()}")

    print(f"\n[3/4] 编码特征 (训练: {_n_train}, 测试: {_n_test}, T_sim={_T_sim})...")
    print(f"  使用 {'连续输入' if _use_cont else '二值输入'}")
    print(f"  特征: {'SNN(1000)+PIX(1000)=2000D' if _ret_pix else 'SNN(1000D)'}")

    t0 = time.time()
    train_feat = network.encode_dataset(
        x_train, T_sim=_T_sim, theta_g=cfg.THETA_G,
        subset=_n_train, verbose=True,
        use_continuous_input=_use_cont,
        return_pixel_features=_ret_pix,
        normalize_per_image=_norm,
    )
    t1 = time.time()
    print(f"  训练集编码耗时: {t1-t0:.1f}s ({_n_train/(t1-t0):.1f} img/s)")

    t0 = time.time()
    test_feat = network.encode_dataset(
        x_test, T_sim=_T_sim, theta_g=cfg.THETA_G,
        subset=_n_test, verbose=True,
        use_continuous_input=_use_cont,
        return_pixel_features=_ret_pix,
        normalize_per_image=_norm,
    )
    t1 = time.time()
    print(f"  测试集编码耗时: {t1-t0:.1f}s ({_n_test/(t1-t0):.1f} img/s)")

    print(f"\n[4/4] 训练逻辑回归分类器...")
    print(f"  特征维度: {train_feat.shape[1]}")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_feat)
    X_test_scaled = scaler.transform(test_feat)

    clf = LogisticRegression(
        max_iter=cfg.LR_MAX_ITER, multi_class='multinomial',
        solver='lbfgs', n_jobs=1, random_state=cfg.SEED, C=cfg.LR_C,
    )
    t0 = time.time()
    clf.fit(X_train_scaled, y_train[:_n_train])
    t1 = time.time()
    print(f"  分类器训练耗时: {t1-t0:.1f}s")

    train_acc = accuracy_score(y_train[:_n_train], clf.predict(X_train_scaled))
    test_acc = accuracy_score(y_test[:_n_test], clf.predict(X_test_scaled))

    print(f"\n  训练准确率: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"  测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")

    if return_classifier:
        return test_acc, (scaler, clf, network)
    return test_acc
