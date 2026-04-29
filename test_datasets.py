"""
多数据集测试脚本 —— 下载 28×32 / 32×32 数据集，
直接用现有 SNN 模型编码 + 逻辑回归分类，不修改任何核心代码。

运行方式:
    python test_datasets.py                             # 测试已有数据
    python test_datasets.py --quick                     # 极速 (500 训练 / 200 测试)
    python test_datasets.py --datasets mnist,fashion     # 只测指定数据集
    python test_datasets.py --list                      # 列出已下载的数据
    python test_datasets.py --redownload                # 强制重新下载
"""

import sys
import os
import time
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpikingNetwork


def download_with_retry(dataset_name, n_retry=5, delay=3):
    """带重试的 torchvision 数据集下载"""
    try:
        import torchvision
        import torchvision.transforms as transforms
    except ImportError:
        raise ImportError("需要 torchvision，运行: pip install torchvision")

    dataset_map = {
        'mnist':   ('MNIST',       28),
        'fashion': ('FashionMNIST', 28),
        'emnist':  ('EMNIST',      28),
        'cifar10': ('CIFAR10',     32),
    }

    if dataset_name not in dataset_map:
        raise ValueError(f"不支持的数据集: {dataset_name}，可用: {list(dataset_map.keys())}")

    cls_name, _ = dataset_map[dataset_name]
    DatasetClass = getattr(torchvision.datasets, cls_name)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Grayscale(num_output_channels=1),
    ])

    kwargs = {'root': './data', 'transform': transform, 'download': True}
    if dataset_name == 'emnist':
        kwargs['split'] = 'balanced'

    for attempt in range(1, n_retry + 1):
        try:
            train_set = DatasetClass(train=True, **kwargs)
            test_set = DatasetClass(train=False, **kwargs)
            return train_set, test_set
        except Exception as e:
            print(f"  下载第 {attempt} 次失败: {str(e)[:60]}")
            if attempt < n_retry:
                print(f"  等待 {delay}s 后重试...")
                time.sleep(delay)
            else:
                raise RuntimeError(f"下载 {dataset_name} 失败，请检查网络后重试")


def load_dataset(dataset_name, verbose=True):
    """加载单个数据集，返回统一格式"""
    train_set, test_set = download_with_retry(dataset_name)

    x_train = np.array([img.numpy().squeeze() for img, _ in train_set]).astype(np.float32)
    y_train = np.array([label for _, label in train_set])
    x_test  = np.array([img.numpy().squeeze() for img, _ in test_set]).astype(np.float32)
    y_test  = np.array([label for _, label in test_set])

    H, W = x_train.shape[1], x_train.shape[2]
    n_classes = len(np.unique(y_train))

    if verbose:
        print(f"  图像: {H}×{W} | 类别: {n_classes} | "
              f"训练: {len(x_train)} | 测试: {len(x_test)}")

    return (x_train, y_train), (x_test, y_test), (H, W), n_classes


def test_dataset(dataset_name, n_train=3000, n_test=1000, seed=42, verbose=True):
    """测试单个数据集：SNN 编码 → 逻辑回归"""
    np.random.seed(seed)

    if verbose:
        print(f"\n{'─' * 60}")
        print(f"  数据集: {dataset_name}")
        print(f"{'─' * 60}")

    (x_train, y_train), (x_test, y_test), (H, W), n_classes = load_dataset(dataset_name, verbose=verbose)

    x_train = x_train[:n_train]
    y_train = y_train[:n_train]
    x_test  = x_test[:n_test]
    y_test  = y_test[:n_test]

    net = SpikingNetwork(grid_size=H, seed=seed)
    if verbose:
        print(f"  神经元: {net.n_neurons} | 突触: {net.n_synapses} | "
              f"延迟: {net.syn_delay.min()}-{net.syn_delay.max()}")

    t0 = time.time()
    train_feat = net.encode_dataset(x_train, verbose=verbose)
    test_feat  = net.encode_dataset(x_test,  verbose=False)
    encode_time = time.time() - t0
    speed = 2 * n_train / encode_time if encode_time > 0 else 0
    if verbose:
        print(f"  编码: {encode_time:.1f}s ({speed:.0f} img/s)")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_feat)
    X_test  = scaler.transform(test_feat)

    clf = LogisticRegression(
        max_iter=2000, multi_class='multinomial',
        solver='lbfgs', n_jobs=1, random_state=seed, C=1.0,
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    train_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    test_acc  = float(accuracy_score(y_test,  clf.predict(X_test)))

    if verbose:
        print(f"  训练准确率: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"  测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")

    return {
        'dataset': dataset_name,
        'size': f'{H}×{W}',
        'n_classes': n_classes,
        'n_train': n_train,
        'n_test': n_test,
        'n_features': train_feat.shape[1],
        'test_acc': test_acc,
        'train_acc': train_acc,
        'encode_time': round(encode_time, 1),
        'encode_speed': round(speed, 1),
        'train_time': round(train_time, 1),
        'n_synapses': net.n_synapses,
    }


def list_local_datasets():
    """检查 ./data 目录下已下载的数据集"""
    data_dir = './data'
    if not os.path.exists(data_dir):
        print("  未找到 ./data 目录，尚未下载任何数据集")
        return []

    available = []
    for name in ['MNIST', 'FashionMNIST', 'CIFAR10', 'EMNIST']:
        path = os.path.join(data_dir, name)
        if os.path.exists(os.path.join(path, 'raw')) or os.path.exists(path):
            available.append(name.lower())

    if available:
        print(f"  已下载: {', '.join(available)}")
    else:
        print("  未找到任何已下载的数据集")

    return available


def main():
    args = sys.argv[1:]

    if '--list' in args:
        print("=" * 50)
        print("  本地已下载的数据集")
        print("=" * 50)
        list_local_datasets()
        return

    n_train, n_test = 3000, 1000
    if '--full' in args:
        n_train, n_test = 20000, 5000
    elif '--quick' in args:
        n_train, n_test = 500, 200

    # 确定数据集列表
    all_datasets = ['mnist', 'fashion', 'emnist', 'cifar10']
    for arg in args:
        if arg.startswith('--datasets'):
            idx = args.index(arg)
            all_datasets = [d.strip().lower() for d in args[idx + 1].split(',')]

    print("=" * 60)
    print(f"  SNN 多数据集测试 (n_train={n_train}, n_test={n_test})")
    print(f"  核心模型: 未作任何修改")
    print(f"  数据集: {', '.join(all_datasets)}")
    print("=" * 60)

    results = []
    for ds_name in all_datasets:
        try:
            result = test_dataset(ds_name, n_train=n_train, n_test=n_test, verbose=True)
            results.append(result)
        except Exception as e:
            print(f"\n  ❌ {ds_name} 测试失败: {e}")
            results.append({
                'dataset': ds_name, 'status': 'failed',
                'error': str(e)[:100],
            })

    # 汇总
    print(f"\n\n{'=' * 70}")
    print(f"  {'数据集':<12} {'尺寸':<8} {'准确率':<18} {'速度':<12} {'突触':<8}")
    print(f"{'-' * 70}")
    for r in results:
        if 'test_acc' in r:
            print(f"  {r['dataset']:<12} {r['size']:<8} "
                  f"{r['test_acc']:.4f} ({r['test_acc']*100:.2f}%)   "
                  f"{r['encode_speed']:.0f} img/s  {r['n_synapses']}")
        else:
            print(f"  {r['dataset']:<12} {'FAILED':<26} {r.get('error','')[:40]}")
    print(f"{'=' * 70}")

    with open('dataset_test_results.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存到: dataset_test_results.json")


if __name__ == '__main__':
    main()
