import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
"""使用LSTM时序模型"""
# =========================================================
# 0. 全局配置
# =========================================================

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_RANGE = (0.0, 2*np.pi)     # 训练只覆盖一个周期
TEST_RANGE  = (0.0, 8*np.pi)     # 外推覆盖 4 个周期
NOISE_STD   = 0.05
STEP        = 0.02               # 采样步长（弧度）
TARGET_PERIOD = 2*np.pi          # 理论周期


# =========================================================
# 1. 数据构造
# =========================================================
def make_series(x_min, x_max, step, noise_std):
    x = np.arange(x_min, x_max, step)
    y = np.sin(x) + np.random.randn(len(x)) * noise_std
    return x, y

def make_dataset(x, y, seq_len):
    """滑窗构造 (seq_len -> 1) 样本, 输入为标量相位, 输出为下一个 y"""
    X, Y = [], []
    for i in range(len(x) - seq_len):
        X.append(x[i:i+seq_len])          # 输入: 相位
        Y.append(y[i+seq_len])            # 目标: 下一个 y
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)  # (N, L, 1)
    Y = torch.tensor(np.array(Y), dtype=torch.float32).unsqueeze(-1)  # (N, 1)
    return X.to(DEVICE), Y.to(DEVICE)


# =========================================================
# 2. 模型
# =========================================================
class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, state=None):
        out, state = self.lstm(x, state)
        return self.fc(out), state   # (N, L, 1), state


# =========================================================
# 3. 训练
# =========================================================
def train(model, X, Y, epochs=200, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        pred, _ = model(X)
        loss = loss_fn(pred[:, -1], Y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (ep+1) % 40 == 0:
            print(f"epoch {ep+1:3d} | loss {loss.item():.5f}")
    return losses


# =========================================================
# 4. 推理：给定相位序列，固定初态，输出预测
# =========================================================
@torch.no_grad()
def predict_series(model, x_vals, hidden_size=32, num_layers=2):
    model.eval()
    h0 = torch.zeros(num_layers, 1, hidden_size, device=DEVICE)
    c0 = torch.zeros(num_layers, 1, hidden_size, device=DEVICE)
    # 注意: batch_first=True → (batch=1, seq_len, feat=1)
    x = torch.tensor(x_vals, dtype=torch.float32, device=DEVICE).reshape(1, -1, 1)
    out, _ = model(x, (h0, c0))
    return out.squeeze(-1).squeeze(0).cpu().numpy()   # (seq,)


# =========================================================
# 5. 三种周期检验方法（封装成函数）
# =========================================================
def period_by_autocorr(pred, step):
    """方法 A: 归一化自相关, 找第一个显著峰"""
    p = pred - pred.mean()
    ac = np.correlate(p, p, mode='full')[len(p)-1:]
    ac = ac / (ac[0] + 1e-12)
    min_lag = max(int((0.5*np.pi)/step), 1)
    peak_lag = min_lag + np.argmax(ac[min_lag:])
    return peak_lag * step, ac, peak_lag

def period_by_mismatch(pred, step, t_min=0.5*np.pi, t_max=6*np.pi, n=600):
    """方法 B: 扫候选周期, 找平均失配最小处"""
    candidates = np.linspace(t_min, t_max, n)
    errs = []
    for T in candidates:
        k = int(round(T/step))
        if k < 1 or k >= len(pred)//2:
            errs.append(np.inf); continue
        errs.append(np.abs(pred[:-k] - pred[k:]).mean())
    errs = np.array(errs)
    return candidates[np.argmin(errs)], candidates, errs

def period_by_fft(pred, step):
    """方法 C: FFT 找主频 → 周期"""
    p = pred - pred.mean()
    freqs = np.fft.rfftfreq(len(p), d=step)
    spec = np.abs(np.fft.rfft(p))
    idx = np.argmax(spec[1:]) + 1
    return 1.0/freqs[idx], freqs, spec

def hidden_state_similarity(model, x_vals, T, hidden_size=32, num_layers=2):
    model.eval()
    with torch.no_grad():
        h0 = torch.zeros(num_layers, 1, hidden_size, device=DEVICE)
        c0 = torch.zeros_like(h0)
        x = torch.tensor(x_vals, dtype=torch.float32, device=DEVICE).reshape(1, -1, 1)
        out, _ = model.lstm(x, (h0, c0))     # (1, seq, hidden)
    H = out.squeeze(0).cpu().numpy()          # (seq, hidden)
    k = int(round(T / (x_vals[1]-x_vals[0])))

    if k < 1 or k >= len(H):
        return float('nan')
    a, b = H[:-k], H[k:]
    sim = np.sum(a*b, axis=1) / (np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)
    return float(sim.mean())


# =========================================================
# 6. 建模 + 训练
# =========================================================
SEQ_LEN = 50
x_tr, y_tr = make_series(*TRAIN_RANGE, STEP, NOISE_STD)
X_tr, Y_tr = make_dataset(x_tr, y_tr, SEQ_LEN)

model = LSTMRegressor(hidden_size=32, num_layers=2).to(DEVICE)
print("训练中（仅覆盖 [0, 2π]）...")
losses = train(model, X_tr, Y_tr, epochs=200, lr=1e-2)


# =========================================================
# 7. 外推测试：喂到 8π（4 个周期）
# =========================================================
x_test = np.arange(TEST_RANGE[0], TEST_RANGE[1], STEP)
pred_test = predict_series(model, x_test)
y_true_test = np.sin(x_test)
mse_all = np.mean((pred_test - y_true_test)**2)
print(f"\n外推范围 {TEST_RANGE}, 全段 MSE = {mse_all:.4f}")


# =========================================================
# 8. 三种方法检验
# =========================================================
print("\n===== 周期检验结果 =====")
print(f"理论周期 T* = {TARGET_PERIOD:.4f}")

T_a, ac, lag_a = period_by_autocorr(pred_test, STEP)
print(f"[A 自相关] 估计周期 = {T_a:.4f}  误差 = {abs(T_a-TARGET_PERIOD):.4f}")

T_b, cand_b, errs_b = period_by_mismatch(pred_test, STEP)
print(f"[B 失配扫描] 估计周期 = {T_b:.4f}  误差 = {abs(T_b-TARGET_PERIOD):.4f}")

T_c, freqs_c, spec_c = period_by_fft(pred_test, STEP)
print(f"[C FFT] 估计周期 = {T_c:.4f}  误差 = {abs(T_c-TARGET_PERIOD):.4f}")

sim = hidden_state_similarity(model, x_test, TARGET_PERIOD)
print(f"[隐藏状态] 跨 2π 平均余弦相似度 = {sim:.4f}  (越接近1越说明真编码了周期)")


# =========================================================
# 9. 可视化
# =========================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax = axes[0, 0]
ax.plot(x_test, y_true_test, 'k--', lw=1, label='true sin(x)')
ax.plot(x_test, pred_test, 'r-', lw=1, label='LSTM pred')
for n in range(1, 5):
    ax.axvline(n*TARGET_PERIOD, color='gray', ls=':', lw=0.8)
ax.set_title(f"Extrapolation to {TEST_RANGE[1]/np.pi:.0f}π (MSE={mse_all:.4f})")
ax.set_xlabel("x (rad)"); ax.legend()

ax = axes[0, 1]
lags = np.arange(len(ac)) * STEP
ax.plot(lags, ac)
for n in range(1, 5):
    ax.axvline(n*TARGET_PERIOD, color='r', ls=':', lw=0.8)
ax.set_title(f"[A] Autocorr, est T={T_a:.2f}")
ax.set_xlabel("lag (rad)")

ax = axes[1, 0]
ax.plot(cand_b, errs_b)
ax.axvline(TARGET_PERIOD, color='r', ls='--', label='2π')
ax.set_title(f"[B] Mismatch, est T={T_b:.2f}")
ax.set_xlabel("candidate period"); ax.legend()

ax = axes[1, 1]
ax.plot(freqs_c[1:], spec_c[1:])
ax.axvline(1/TARGET_PERIOD, color='r', ls='--', label='f=1/(2π)')
ax.set_title(f"[C] FFT, est T={T_c:.2f}")
ax.set_xlabel("freq (1/rad)"); ax.legend()

plt.tight_layout()
plt.savefig("lstm_period_check.png", dpi=120)
plt.show()