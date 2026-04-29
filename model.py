import numpy as np
from config import Config

cfg = Config()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100, 100)))


class StatefulNeuron:
    __slots__ = ('id', 'gamma', 'beta', 'R', 's', 'I')

    def __init__(self, neuron_id, gamma=None, beta=None, R=None):
        self.id = neuron_id
        self.gamma = gamma if gamma is not None else cfg.GAMMA
        self.beta = beta if beta is not None else cfg.BETA
        self.R = R if R is not None else cfg.R
        self.s = 0.0
        self.I = 0.0

    def reset(self):
        self.s = 0.0
        self.I = 0.0


class DelayedSynapse:
    __slots__ = ('source_id', 'target_id', 'distance', 'w', 'T', 'eta',
                 'v', 'delay', 'r2_prev')

    def __init__(self, source_id, target_id, distance,
                 w=None, T_init=None, eta=None, v=None):
        self.source_id = source_id
        self.target_id = target_id
        self.distance = distance
        self.w = w if w is not None else cfg.W
        self.T = T_init if T_init is not None else cfg.T_INIT
        self.eta = eta if eta is not None else cfg.ETA
        self.v = v if v is not None else cfg.V
        self.delay = max(1, int(np.ceil(distance / self.v)))
        self.r2_prev = -1.0

    def reset(self):
        self.T = cfg.T_INIT
        self.r2_prev = -1.0

    def transmit(self):
        r1 = np.random.random()
        r2 = np.random.random()
        success = r1 > self.T
        if self.r2_prev >= 0.0:
            if r2 > self.r2_prev:
                self.T = self.T + self.eta * (1.0 - self.T)
            else:
                self.T = self.T - self.eta * self.T
        self.T = np.clip(self.T, 0.0, 1.0)
        self.r2_prev = r2
        return success


class SpikingNetwork:
    def __init__(self, n_neurons=None, n_connections=None, grid_size=None,
                 v=None, gamma=None, beta=None, R=None,
                 w=None, T_init=None, eta=None, seed=None,
                 output_layer_size=0):
        self.n_neurons = n_neurons if n_neurons is not None else cfg.N_NEURONS
        self.n_connections = n_connections if n_connections is not None else cfg.N_CONNECTIONS
        self.grid_size = grid_size if grid_size is not None else cfg.GRID_SIZE
        self.gamma = gamma if gamma is not None else cfg.GAMMA
        self.beta = beta if beta is not None else cfg.BETA
        self.R = R if R is not None else cfg.R
        self.w = w if w is not None else cfg.W
        self.T_init = T_init if T_init is not None else cfg.T_INIT
        self.eta = eta if eta is not None else cfg.ETA
        self.v = v if v is not None else cfg.V
        self.output_layer_size = output_layer_size
        self.output_start = self.n_neurons - output_layer_size if output_layer_size > 0 else self.n_neurons

        np.random.seed(seed if seed is not None else cfg.SEED)
        self.positions = np.random.uniform(0, self.grid_size, (self.n_neurons, 2))

        self.neurons = [StatefulNeuron(i, gamma, beta, R) for i in range(self.n_neurons)]
        self._build_topology()

    def _build_topology(self):
        n = self.n_neurons
        K = self.n_connections
        output_start = self.output_start
        all_sources = []
        all_targets = []
        all_delays = []

        self.neuron_syn_start = np.zeros(n + 1, dtype=np.int32)
        for i in range(n):
            self.neuron_syn_start[i] = len(all_sources)
            if i >= output_start:
                continue
            dists = np.sqrt(np.sum((self.positions - self.positions[i]) ** 2, axis=1))
            dists[i] = np.inf
            nearest = np.argpartition(dists, K)[:K]
            for j in nearest:
                d = np.sqrt(np.sum((self.positions[i] - self.positions[j]) ** 2))
                all_sources.append(i)
                all_targets.append(j)
                all_delays.append(max(1, int(np.ceil(d / (self.v if self.v > 0 else 1e-6)))))
        self.neuron_syn_start[n] = len(all_sources)

        self.n_synapses = len(all_sources)
        self.syn_source = np.array(all_sources, dtype=np.int32)
        self.syn_target = np.array(all_targets, dtype=np.int32)
        self.syn_delay = np.array(all_delays, dtype=np.int32)
        self.syn_weight = np.full(self.n_synapses, self.w, dtype=np.float64)
        self.syn_T = np.full(self.n_synapses, self.T_init, dtype=np.float64)
        self.syn_r2_prev = np.full(self.n_synapses, -1.0, dtype=np.float64)

        self.neuron_syn_idx = np.zeros((n, K), dtype=np.int32)
        for i in range(n):
            start = self.neuron_syn_start[i]
            self.neuron_syn_idx[i] = np.arange(start, start + K)

        self.max_delay = int(self.syn_delay.max()) if self.n_synapses > 0 else 0

    def _get_pixel_values(self, image):
        h = w = self.grid_size
        pos = self.positions
        x = np.clip(pos[:, 0], 0, w - 1)
        y = np.clip(pos[:, 1], 0, h - 1)
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        dx = x - x0
        dy = y - y0
        return (image[y0, x0] * (1 - dx) + image[y0, x1] * dx) * (1 - dy) \
             + (image[y1, x0] * (1 - dx) + image[y1, x1] * dx) * dy

    def simulate(self, image, T_sim=None, theta_g=None, use_continuous_input=None):
        n = self.n_neurons
        K = self.n_connections
        _T_sim = T_sim if T_sim is not None else cfg.T_SIM
        _theta_g = theta_g if theta_g is not None else cfg.THETA_G
        _use_cont = use_continuous_input if use_continuous_input is not None else cfg.USE_CONTINUOUS_INPUT

        s = np.zeros(n, dtype=np.float64)
        I = np.zeros(n, dtype=np.float64)
        state_integral = np.zeros(n, dtype=np.float64)

        pixel_values = self._get_pixel_values(image)
        if _use_cont:
            input_current = pixel_values.astype(np.float64)
        else:
            input_current = (pixel_values > _theta_g).astype(np.float64)

        syn_T = self.syn_T.copy()
        syn_r2 = self.syn_r2_prev.copy()
        eta = self.eta

        max_events_per_step = n * K
        buf_size = _T_sim + self.max_delay + 1
        event_targets = np.zeros((buf_size, max_events_per_step), dtype=np.int32)
        event_counts = np.zeros(buf_size, dtype=np.int32)

        for t in range(_T_sim):
            ec = event_counts[t]
            if ec > 0:
                np.add.at(I, event_targets[t, :ec], self.w)
            I += input_current
            s = self.gamma * s + I
            I.fill(0.0)
            state_integral += s

            p = sigmoid(self.beta * s)
            fired = np.where(np.random.random(n) < p)[0]
            if len(fired) > 0:
                s[fired] = np.maximum(0.0, s[fired] - self.R)

                if self.output_layer_size > 0:
                    propagate = fired[fired < self.output_start]
                else:
                    propagate = fired
                if len(propagate) > 0:
                    syn_idx = self.neuron_syn_idx[propagate].ravel()
                    ns = len(syn_idx)
                    r1 = np.random.random(ns)
                    r2 = np.random.random(ns)
                    T_vals = syn_T[syn_idx]
                    r2_prev = syn_r2[syn_idx]

                    transmit = r1 > T_vals
                    has_prev = r2_prev >= 0.0
                    if np.any(has_prev):
                        inc = r2[has_prev] > r2_prev[has_prev]
                        T_sub = T_vals[has_prev]
                        T_vals[has_prev] = np.where(
                            inc, T_sub + eta * (1.0 - T_sub), T_sub - eta * T_sub
                        )
                    T_vals[:] = np.clip(T_vals, 0.0, 1.0)
                    syn_T[syn_idx] = T_vals
                    syn_r2[syn_idx] = r2

                    if np.any(transmit):
                        tx_syn_idx = syn_idx[transmit]
                        tx_targets = self.syn_target[tx_syn_idx]
                        tx_delays = self.syn_delay[tx_syn_idx]
                        arrival = t + tx_delays
                        valid = arrival < _T_sim
                        if np.any(valid):
                            valid_arrival = arrival[valid]
                            valid_targets = tx_targets[valid]
                            unique_times = np.unique(valid_arrival)
                            for at in unique_times:
                                tm = (valid_arrival == at)
                                cnt = np.sum(tm)
                                start = event_counts[at]
                                event_targets[at, start:start + cnt] = valid_targets[tm]
                                event_counts[at] = start + cnt

        self.syn_T = syn_T
        self.syn_r2_prev = syn_r2
        return state_integral

    def simulate_with_counts(self, image, T_sim=None, theta_g=None, use_continuous_input=None):
        n = self.n_neurons
        K = self.n_connections
        _T_sim = T_sim if T_sim is not None else cfg.T_SIM
        _theta_g = theta_g if theta_g is not None else cfg.THETA_G
        _use_cont = use_continuous_input if use_continuous_input is not None else cfg.USE_CONTINUOUS_INPUT

        s = np.zeros(n, dtype=np.float64)
        I = np.zeros(n, dtype=np.float64)
        state_integral = np.zeros(n, dtype=np.float64)
        spike_counts = np.zeros(n, dtype=np.int32)

        pixel_values = self._get_pixel_values(image)
        if _use_cont:
            input_current = pixel_values.astype(np.float64)
        else:
            input_current = (pixel_values > _theta_g).astype(np.float64)

        syn_T = self.syn_T.copy()
        syn_r2 = self.syn_r2_prev.copy()
        eta = self.eta

        max_events_per_step = n * K
        buf_size = _T_sim + self.max_delay + 1
        event_targets = np.zeros((buf_size, max_events_per_step), dtype=np.int32)
        event_counts = np.zeros(buf_size, dtype=np.int32)

        for t in range(_T_sim):
            ec = event_counts[t]
            if ec > 0:
                np.add.at(I, event_targets[t, :ec], self.w)
            I += input_current
            s = self.gamma * s + I
            I.fill(0.0)
            state_integral += s

            p = sigmoid(self.beta * s)
            fired = np.where(np.random.random(n) < p)[0]
            if len(fired) > 0:
                s[fired] = np.maximum(0.0, s[fired] - self.R)
                spike_counts[fired] += 1

                if self.output_layer_size > 0:
                    propagate = fired[fired < self.output_start]
                else:
                    propagate = fired
                if len(propagate) > 0:
                    syn_idx = self.neuron_syn_idx[propagate].ravel()
                    ns = len(syn_idx)
                    r1 = np.random.random(ns)
                    r2 = np.random.random(ns)
                    T_vals = syn_T[syn_idx]
                    r2_prev = syn_r2[syn_idx]

                    transmit = r1 > T_vals
                    has_prev = r2_prev >= 0.0
                    if np.any(has_prev):
                        inc = r2[has_prev] > r2_prev[has_prev]
                        T_sub = T_vals[has_prev]
                        T_vals[has_prev] = np.where(
                            inc, T_sub + eta * (1.0 - T_sub), T_sub - eta * T_sub
                        )
                    T_vals[:] = np.clip(T_vals, 0.0, 1.0)
                    syn_T[syn_idx] = T_vals
                    syn_r2[syn_idx] = r2

                    if np.any(transmit):
                        tx_syn_idx = syn_idx[transmit]
                        tx_targets = self.syn_target[tx_syn_idx]
                        tx_delays = self.syn_delay[tx_syn_idx]
                        arrival = t + tx_delays
                        valid = arrival < _T_sim
                        if np.any(valid):
                            valid_arrival = arrival[valid]
                            valid_targets = tx_targets[valid]
                            unique_times = np.unique(valid_arrival)
                            for at in unique_times:
                                tm = (valid_arrival == at)
                                cnt = np.sum(tm)
                                start = event_counts[at]
                                event_targets[at, start:start + cnt] = valid_targets[tm]
                                event_counts[at] = start + cnt

        self.syn_T = syn_T
        self.syn_r2_prev = syn_r2
        return state_integral, spike_counts

    def encode_dataset(self, images, T_sim=None, theta_g=None, verbose=True,
                       subset=None, use_continuous_input=None,
                       normalize_per_image=None, return_pixel_features=None):
        import time
        if subset is not None:
            images = images[:subset]
        n_samples = len(images)
        _use_cont = use_continuous_input if use_continuous_input is not None else cfg.USE_CONTINUOUS_INPUT
        _norm = normalize_per_image if normalize_per_image is not None else cfg.NORMALIZE_PER_IMAGE
        _ret_pix = return_pixel_features if return_pixel_features is not None else cfg.RETURN_PIXEL_FEATURES

        n_feat = self.n_neurons * 2 if _ret_pix else self.n_neurons
        features = np.zeros((n_samples, n_feat), dtype=np.float32)
        start_time = time.time()

        for idx in range(n_samples):
            snn_feat = self.simulate(images[idx], T_sim, theta_g, use_continuous_input=_use_cont)
            if _ret_pix:
                pix_feat = self._get_pixel_values(images[idx]).astype(np.float32)
                if _norm:
                    m, s = pix_feat.mean(), pix_feat.std()
                    if s > 1e-8:
                        pix_feat = (pix_feat - m) / s
                features[idx, :self.n_neurons] = snn_feat
                features[idx, self.n_neurons:] = pix_feat
            else:
                features[idx] = snn_feat

            if verbose and (idx + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = (idx + 1) / elapsed
                remaining = (n_samples - idx - 1) / rate
                print(f"  进度: {idx + 1}/{n_samples} | 速度: {rate:.1f} img/s | 预计剩余: {remaining:.0f}s", flush=True)

        if not _ret_pix and _norm:
            for i in range(n_samples):
                m, s = features[i].mean(), features[i].std()
                if s > 1e-8:
                    features[i] = (features[i] - m) / s

        return features
