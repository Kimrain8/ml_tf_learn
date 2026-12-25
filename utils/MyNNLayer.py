# nn_layers.py
import numpy as np


class LayerNorm:
    """LayerNorm, 沿最后一维归一化。支持任意 (..., D) 输入。"""

    def __init__(self, d_model, eps=1e-5):
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.gamma = np.ones(self.d_model, dtype=float)
        self.beta  = np.zeros(self.d_model, dtype=float)

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        mu = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mu) * inv_std
        out = self.gamma * x_hat + self.beta
        cache = {'x_hat': x_hat, 'inv_std': inv_std}
        return out, cache

    def backward(self, dout, cache):
        x_hat = cache['x_hat']
        inv_std = cache['inv_std']
        D = x_hat.shape[-1]
        axes = tuple(range(dout.ndim - 1))
        dgamma = np.sum(dout * x_hat, axis=axes)
        dbeta  = np.sum(dout, axis=axes)
        dx_hat = dout * self.gamma
        dx = (inv_std / D) * (
            D * dx_hat
            - np.sum(dx_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        )
        return dx, dgamma, dbeta

    def apply_gradients(self, grads, alpha=0.01, clip=5.0):
        self.gamma -= alpha * np.clip(grads['gamma'], -clip, clip)
        self.beta  -= alpha * np.clip(grads['beta'],  -clip, clip)

    def get_params(self):
        return {'gamma': self.gamma.copy(), 'beta': self.beta.copy()}

    def set_params(self, d):
        self.gamma = np.asarray(d['gamma'], dtype=float).copy()
        self.beta  = np.asarray(d['beta'],  dtype=float).copy()

    def n_params(self):
        return 2 * self.d_model


class SelfAttention:
    """多头自注意力 (不含 LN / 残差, 由调用方组合)。"""

    _PARAM_KEYS = ('w_q', 'b_q', 'w_k', 'b_k', 'w_v', 'b_v', 'w_o', 'b_o')

    def __init__(self, d_model, num_heads=1, init_scale=0.02):
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} 不能被 num_heads={num_heads} 整除")
        self.d_model   = int(d_model)
        self.num_heads = int(num_heads)
        self.d_head    = self.d_model // self.num_heads
        self.scale     = 1.0 / np.sqrt(self.d_head)
        D = self.d_model
        self.w_q = init_scale * np.random.randn(D, D); self.b_q = np.zeros([1, D])
        self.w_k = init_scale * np.random.randn(D, D); self.b_k = np.zeros([1, D])
        self.w_v = init_scale * np.random.randn(D, D); self.b_v = np.zeros([1, D])
        self.w_o = init_scale * np.random.randn(D, D); self.b_o = np.zeros([1, D])

    def forward(self, X):
        if X.ndim != 3:
            raise ValueError(f"SelfAttention 需要 3D 输入 (N,T,D), 收到 {X.shape}")
        N, T, D = X.shape
        if D != self.d_model:
            raise ValueError(f"输入 D={D} != d_model={self.d_model}")
        H, dh = self.num_heads, self.d_head

        Q = np.dot(X, self.w_q) + self.b_q
        K = np.dot(X, self.w_k) + self.b_k
        V = np.dot(X, self.w_v) + self.b_v
        Q = Q.reshape(N, T, H, dh).transpose(0, 2, 1, 3)
        K = K.reshape(N, T, H, dh).transpose(0, 2, 1, 3)
        V = V.reshape(N, T, H, dh).transpose(0, 2, 1, 3)

        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * self.scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        e = np.exp(scores)
        A = e / np.sum(e, axis=-1, keepdims=True)

        context = np.matmul(A, V)
        context = context.transpose(0, 2, 1, 3).reshape(N, T, D)
        out = np.dot(context, self.w_o) + self.b_o

        cache = {'X': X, 'Q': Q, 'K': K, 'V': V, 'A': A, 'context': context,
                 'H': H, 'dh': dh, 'T': T, 'D': D, 'scale': self.scale}
        return out, cache

    def backward(self, dO, cache):
        X = cache['X']; Q = cache['Q']; K = cache['K']; V = cache['V']
        A = cache['A']; context = cache['context']
        H = cache['H']; dh = cache['dh']; T = cache['T']; D = cache['D']
        scale = cache['scale']; N = X.shape[0]

        dO_2d      = dO.reshape(-1, D)
        context_2d = context.reshape(-1, D)
        dW_o = context_2d.T @ dO_2d
        db_o = dO_2d.sum(axis=0, keepdims=True)

        d_context = np.dot(dO, self.w_o.T).reshape(N, T, H, dh).transpose(0, 2, 1, 3)
        dA = np.matmul(d_context, V.transpose(0, 1, 3, 2))
        dV = np.matmul(A.transpose(0, 1, 3, 2), d_context)

        d_scores = A * (dA - np.sum(A * dA, axis=-1, keepdims=True)) * scale
        dQ = np.matmul(d_scores, K)
        dK = np.matmul(d_scores.transpose(0, 1, 3, 2), Q)
        dQ = dQ.transpose(0, 2, 1, 3).reshape(N, T, D)
        dK = dK.transpose(0, 2, 1, 3).reshape(N, T, D)
        dV = dV.transpose(0, 2, 1, 3).reshape(N, T, D)

        X_2d  = X.reshape(-1, D)
        dQ_2d = dQ.reshape(-1, D)
        dK_2d = dK.reshape(-1, D)
        dV_2d = dV.reshape(-1, D)

        grads = {
            'w_q': X_2d.T @ dQ_2d, 'b_q': dQ_2d.sum(axis=0, keepdims=True),
            'w_k': X_2d.T @ dK_2d, 'b_k': dK_2d.sum(axis=0, keepdims=True),
            'w_v': X_2d.T @ dV_2d, 'b_v': dV_2d.sum(axis=0, keepdims=True),
            'w_o': dW_o,           'b_o': db_o,
        }
        dX = (np.dot(dQ, self.w_q.T) +
              np.dot(dK, self.w_k.T) +
              np.dot(dV, self.w_v.T))
        return dX, grads

    def apply_gradients(self, grads, alpha=0.01, clip=5.0):
        for k in self._PARAM_KEYS:
            arr = getattr(self, k)
            arr -= alpha * np.clip(grads[k], -clip, clip)

    def get_params(self):
        return {k: getattr(self, k).copy() for k in self._PARAM_KEYS}

    def set_params(self, d):
        for k in self._PARAM_KEYS:
            setattr(self, k, np.asarray(d[k], dtype=float).copy())

    def n_params(self):
        D = self.d_model
        return 4 * (D * D + D)