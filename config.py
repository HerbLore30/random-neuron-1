import numpy as np

class Config:
    SEED = 42

    N_NEURONS = 1000
    N_CONNECTIONS = 10
    GRID_SIZE = 28

    GAMMA = 0.9
    BETA = 2.0
    R = 0.5

    W = 0.1
    T_INIT = 0.5
    ETA = 0.05
    V = 2.0

    T_SIM = 50
    THETA_G = 0.5

    N_TRAIN = 20000
    N_TEST = 5000

    LR_C = 1.0
    LR_MAX_ITER = 2000

    USE_CONTINUOUS_INPUT = True
    RETURN_PIXEL_FEATURES = True
    NORMALIZE_PER_IMAGE = True
