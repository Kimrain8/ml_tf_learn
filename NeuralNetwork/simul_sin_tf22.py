import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ================= 配置 =================
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STEP = 0.02
TRAIN_RANGE = (0.0, 2*np.pi)
TEST_RANGE  = (0.0, 8*np.pi)
TARGET_PERIOD = 2*np.pi

# ================= 模型修改：加入位置编码 + Tanh输出 =================
class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        # 输入特征改为 3: [x, sin(x), cos(x)]
        self.lstm = nn.LSTM(3, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.tanh = nn.Tanh()

    def forward(self, x, state=None):
        out, state = self.lstm(x, state)
        # 强制输出限制在 [-1, 1]，符合 sin 的范围
        return self.tanh(self.fc(out)), state

# ================= 推理函数 (保持 batch=1) =================
@torch.no_grad()
def predict_series(model, x_vals, hidden_size=64, num_layers=2):
    model.eval()
    h0 = torch.zeros(num_layers, 1, hidden_size, device=DEVICE)
    c0 = torch.zeros(num_layers, 1, hidden_size, device=DEVICE)
    
    # 构造输入: [x, sin(x), cos(x)]
    x_tensor = torch.tensor(x_vals, dtype=torch.float32, device=DEVICE)
    features = torch.stack([x_tensor, torch.sin(x_tensor), torch.cos(x_tensor)], dim=-1) # (seq, 3)
    features = features.reshape(1, -1, 3) # (batch=1, seq, 3)
    
    out, _ = model(features, (h0, c0))
    return out.squeeze(-1).squeeze(0).cpu().numpy()

# ================= 训练代码 =================
print("准备数据...")
x_train = np.arange(TRAIN_RANGE[0], TRAIN_RANGE[1], STEP)
y_train = np.sin(x_train) + np.random.randn(len(x_train)) * 0.05

x_tr_tensor = torch.tensor(x_train, dtype=torch.float32, device=DEVICE)
X_train = torch.stack([x_tr_tensor, torch.sin(x_tr_tensor), torch.cos(x_tr_tensor)], dim=-1)
X_train = X_train.reshape(1, -1, 3)  # 训练整条序列 (batch=1)
Y_train = torch.tensor(y_train, dtype=torch.float32, device=DEVICE).reshape(1, -1, 1)

model = LSTMRegressor().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

print("训练中（整条序列训练，带 BPTT) ...")
for ep in range(300):
    model.train()
    opt.zero_grad()
    pred, _ = model(X_train)
    # 第一步不计算 loss，让状态稳定
    loss = loss_fn(pred[:, 1:], Y_train[:, 1:]) 
    loss.backward()
    opt.step()
    if (ep+1) % 50 == 0:
        print(f"epoch {ep+1:3d} | loss {loss.item():.5f}")

# ================= 检验 =================
x_test = np.arange(TEST_RANGE[0], TEST_RANGE[1], STEP)
pred_test = predict_series(model, x_test)
y_true_test = np.sin(x_test)

print(f"\n外推全段 MSE = {np.mean((pred_test - y_true_test)**2):.5f}")

# 用之前的方法 A, B, C 检验
def period_by_autocorr(pred, step):
    p = pred - pred.mean()
    ac = np.correlate(p, p, mode='full')[len(p)-1:]
    ac = ac / (ac[0] + 1e-12)
    min_lag = max(int((0.5*np.pi)/step), 1)
    peak_lag = min_lag + np.argmax(ac[min_lag:])
    return peak_lag * step, ac

def period_by_mismatch(pred, step):
    candidates = np.linspace(0.5*np.pi, 6*np.pi, 600)
    errs = []
    for T in candidates:
        k = int(round(T/step))
        if k < 1 or k >= len(pred)//2:
            errs.append(np.inf); continue
        errs.append(np.abs(pred[:-k] - pred[k:]).mean())
    errs = np.array(errs)
    return candidates[np.argmin(errs)], candidates, errs

def period_by_fft(pred, step):
    p = pred - pred.mean()
    freqs = np.fft.rfftfreq(len(p), d=step)
    spec = np.abs(np.fft.rfft(p))
    idx = np.argmax(spec[1:]) + 1
    return 1.0/freqs[idx], freqs, spec

T_a, ac = period_by_autocorr(pred_test, STEP)
T_b, cand_b, errs_b = period_by_mismatch(pred_test, STEP)
T_c, freqs_c, spec_c = period_by_fft(pred_test, STEP)

print("\n===== 周期检验结果 =====")
print(f"理论周期 T* = {TARGET_PERIOD:.4f}")
print(f"[A 自相关]   估计周期 = {T_a:.4f}")
print(f"[B 失配扫描] 估计周期 = {T_b:.4f}")
print(f"[C FFT]      估计周期 = {T_c:.4f}")

# 画图
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ax = axes[0, 0]
ax.plot(x_test, y_true_test, 'k--', label='true sin(x)')
ax.plot(x_test, pred_test, 'r-', label='LSTM pred')
ax.set_title(f"Extrapolation MSE={np.mean((pred_test - y_true_test)**2):.4f}")
ax.legend()

ax = axes[0, 1]
lags = np.arange(len(ac)) * STEP
ax.plot(lags, ac)
ax.axvline(2*np.pi, color='r', ls=':')
ax.set_title(f"[A] Autocorr, est T={T_a:.2f}")

ax = axes[1, 0]
ax.plot(cand_b, errs_b)
ax.axvline(2*np.pi, color='r', ls=':')
ax.set_title(f"[B] Mismatch, est T={T_b:.2f}")

ax = axes[1, 1]
ax.plot(freqs_c[1:], spec_c[1:])
ax.axvline(1/(2*np.pi), color='r', ls=':')
ax.set_title(f"[C] FFT, est T={T_c:.2f}")

plt.tight_layout()
plt.show()