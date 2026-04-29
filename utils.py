import numpy as np
from config import Config

cfg = Config()


def load_mnist():
    try:
        from tensorflow.keras.datasets import mnist
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    except ImportError:
        try:
            import torchvision
            import torchvision.transforms as transforms
            train_dataset = torchvision.datasets.MNIST(
                root='./data', train=True, download=True, transform=transforms.ToTensor()
            )
            test_dataset = torchvision.datasets.MNIST(
                root='./data', train=False, download=True, transform=transforms.ToTensor()
            )
            x_train = np.array([img.numpy().squeeze() for img, _ in train_dataset])
            y_train = np.array([label for _, label in train_dataset])
            x_test = np.array([img.numpy().squeeze() for img, _ in test_dataset])
            y_test = np.array([label for _, label in test_dataset])
        except ImportError:
            raise ImportError("请安装 torchvision 或 tensorflow 来加载 MNIST 数据")
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    return (x_train, y_train), (x_test, y_test)


def bilinear_interpolate_batch(images, positions):
    n_images = images.shape[0]
    n_neurons = positions.shape[0]
    h = w = images.shape[1]

    x = np.clip(positions[:, 0], 0, w - 1)
    y = np.clip(positions[:, 1], 0, h - 1)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = x - x0
    dy = y - y0

    top = (images[:, y0, x0] * (1 - dx) + images[:, y0, x1] * dx)
    bottom = (images[:, y1, x0] * (1 - dx) + images[:, y1, x1] * dx)
    values = top * (1 - dy) + bottom * dy
    return values
