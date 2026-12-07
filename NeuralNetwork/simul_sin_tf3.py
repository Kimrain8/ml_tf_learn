import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
import torch.optim as optim
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
import pandas as pd
import matplotlib.pyplot as plt
import math
from IPython import embed
from utils.MyTf import RegHook, MySinNet
"""三个实验: 1, 使用对角线mask 拟合sin(x); 2, 外推预测能力； 3, 使用时序进行预测"""

# 保证结果可复现
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 之前的 XPosEncoding (用于实验1和2)
class XPosEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        self.register_buffer("div_term", div_term)

    def forward(self, x):
        # x: [B, L, 1]
        arg = x * self.div_term.view(1, 1, -1)
        pe = torch.zeros(*x.shape[:2], self.d_model, device=x.device, dtype=x.dtype)
        pe[..., 0::2] = torch.sin(arg)
        pe[..., 1::2] = torch.cos(arg)
        return pe
# 2. 画注意力图的工具
def plot_heads(attn, batch_idx=0, title=""):
    """绘制第1批次的 的注意力权重
    attn: 需要显示的注意力权重[batch,num_headers,L,L]
    batch_idx: 默认为第1批次
    """
    attn = attn.detach().cpu()
    H = attn.size(1)
    fig, axes = plt.subplots(1, H, figsize=(4 * H, 4))
    if H == 1: axes = [axes]
    for h in range(H):
        im = axes[h].imshow(attn[batch_idx, h], aspect="auto", cmap="viridis")
        axes[h].set_title(f"head {h}")
        axes[h].set_xlabel("key pos"); axes[h].set_ylabel("query pos")
    fig.suptitle(title); fig.colorbar(im, ax=axes, fraction=0.02); plt.show()
# 3. 通用训练函数
def train_model(model, x_train, y_train, epochs=500, lr=1e-3, mask_fn=None):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        if mask_fn:
            pred = model(x_train, mask=mask_fn(x_train.size(1), x_train.device))
        else:
            pred = model(x_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.6f}")
    return model

# 3. 定义对角线 Mask
def get_diag_mask(L, dev):
    mask = torch.full((L, L), float('-inf'), device=dev)
    mask.fill_diagonal_(0.0)
    return mask
def get_causal_mask(seq_len, device, dtype=torch.float32):
    """
    生成 TransformerEncoder 的 causal mask（上三角为 -inf，其余为 0）。

    形状: [seq_len, seq_len]
      mask[i, j] = 0        if j <= i   （允许看到自己和过去）
      mask[i, j] = -inf     if j >  i   （屏蔽未来）

    注意:
      - 这里返回的是"加法 mask"（float），是 nn.TransformerEncoderLayer
        (batch_first=True) 默认接受的格式；不是 bool 的 padding mask。
      - 传入 nn.TransformerEncoder(..., mask=...) 时会被每层复用。
    """
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)        # 上三角（不含对角线）置 -inf
    return mask                                # 对角线 & 下三角 = 0
def get_causal_mask_bool(seq_len, device):
    """
    布尔版 causal mask（True 表示"被屏蔽/不可见"）。
    若你某处需要 bool 语义，可用这个；nn.Transformer 内部 add 时
    会对 float mask 相加，所以主用 float 版即可。
    """
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
                      diagonal=1)
# 4. 多项式模拟
def _to_numpy(A):
    """ndarray / tensor / range / list → numpy 数组（统一入口）。"""
    if hasattr(A, "detach"):                # torch.Tensor
        return A.detach().cpu().numpy()
    if hasattr(A, "numpy"):                 # 某些类 numpy 兼容
        return A.numpy()
    return np.asarray(A, dtype=float)
def poly_simulate(A, coeffs=None, *, func=np.sin, degree=11,
                  x_range=None, method="chebyshev"):
    """
    用多项式模拟任意个点：给定 x 数组 A，输出 y = P(x)。

    参数:
        A        : array-like / tensor / range / list，任意 shape、任意长度
        coeffs   : 可选。若给出多项式系数，直接用该多项式求值（忽略 func/degree）
                   - 升幂列表 [c0, c1, c2, ...] → y = c0 + c1·x + c2·x² + ...
                   - 或 numpy.polynomial.Polynomial 对象
        func     : 参考函数（多项式用来逼近它），默认 np.sin
        degree   : 多项式阶数，默认 11（sin 在单周期内 11 阶切比雪夫已极准）
        x_range  : 拟合区间 (x_min, x_max)。默认取 A 的 [min, max]
        method   : "chebyshev"     切比雪夫插值（默认，数值最稳，推荐）
                   "least_squares" 均匀节点最小二乘（np.polyfit 风格）

    返回:
        np.ndarray，与 A 同 shape 的 y 值
    """
    arr = _to_numpy(A)
    shape = arr.shape
    x = arr.astype(float).ravel()

    # ---------- 模式 1：直接给系数 ----------
    if coeffs is not None:
        P = coeffs if isinstance(coeffs, Polynomial) else Polynomial(coeffs)
        return P(x).reshape(shape)

    # ---------- 决定拟合区间 ----------
    if x_range is None:
        x_min, x_max = float(x.min()), float(x.max())
    else:
        x_min, x_max = map(float, x_range)
    if x_min == x_max:                    # 单点退化
        return np.full(shape, float(func(x_min)))

    # ---------- 模式 2：切比雪夫插值 ----------
    if method == "chebyshev":
        P = Chebyshev.interpolate(func, deg=degree, domain=[x_min, x_max])
        y = P(x)

    # ---------- 模式 3：最小二乘 ----------
    elif method == "least_squares":
        nodes = np.linspace(x_min, x_max, degree + 1)
        c = np.polyfit(nodes, func(nodes), degree)
        y = np.polyval(c, x)

    else:
        raise ValueError(f"unknown method: {method!r}")

    return y.reshape(shape)
def fit_polynomial(A, B=None, degree=None, *, return_coeffs=False):
    """
    用已知点拟合多项式，返回 Polynomial 对象。
    参数:
        A     : x 数组；或 (N, 2) 点集（此时 B=None，每行 (x, y)）
        B     : y 数组
        degree: 多项式阶数
                  None → 精确通过所有点（deg = 唯一 x 个数 - 1）
                  int  → 最小二乘拟合；若 deg > n-1 自动降到 n-1
        return_coeffs: True 时额外返回标准基系数（升幂 [c0, c1, ...]）
    返回:
        P : numpy.polynomial.Polynomial
            - P(x)                 → 求值
            - P.coef               → 当前 window 下的系数（非标准基）
            - P.convert().coef     → 标准基系数 [c0, c1, ...] 使 y=Σ ck·x^k
            - P.deriv()            → 导函数多项式
            - P.roots()            → 零点
        若 return_coeffs=True，返回 (P, coeffs)

    示例:
        >>> P = fit_polynomial([0,1,2,3], [1,3,2,5])
        >>> P(2.5)                              # 求值
        >>> P.convert().coef                    # 标准基系数
    """
    # ---------- 1) 解析输入 ----------
    if B is None:
        pts = _to_numpy(A)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("B=None 时 A 必须是 (N,2) 点集，每行 (x, y)")
        x, y = pts[:, 0], pts[:, 1]
    else:
        x = _to_numpy(A).ravel()
        y = _to_numpy(B).ravel()

    if len(x) != len(y):
        raise ValueError(f"A 和 B 长度不一致: {len(x)} vs {len(y)}")
    if len(x) == 0:
        raise ValueError("至少需要一个已知点")

    n = len(x)
    n_unique = len(np.unique(x))

    # ---------- 2) 决定阶数 ----------
    if degree is None:
        if n_unique < n:
            print(f"[warn] x 有重复值（{n - n_unique} 个），无法精确通过所有点，改用最小二乘")
        deg = n_unique - 1
    else:
        deg = int(degree)
        if deg < 0:
            raise ValueError("degree 必须 ≥ 0")
        if deg > n - 1:
            print(f"[warn] degree={deg} > n-1={n - 1}，降为 {n - 1} 以保证可解")
            deg = n - 1

    # ---------- 3) 拟合 ----------
    # Polynomial.fit 会自动把 [xmin, xmax] 映射到 [-1, 1]，数值远比 np.polyfit 稳
    P = Polynomial.fit(x, y, deg)

    if return_coeffs:
        # .convert() 回到标准基（x^0, x^1, ...），系数才是"人眼可读"的
        coeffs = P.convert().coef
        return P, coeffs
    return P



#获取注意力权重信息
def _call_model(model, x, mask=None):
    # ---------------------------------------------------------------------
    # 工具：可选 mask 调用模型（兼容 forward(x) 与 forward(x, mask=...)）
    # ---------------------------------------------------------------------
    if mask is None:
        return model(x)
    try:
        return model(x, mask=mask)
    except TypeError:
        return model(x)
def get_attention_weights(model, x, layer_names=None, *,
                          use_causal_mask=False,
                          average_attn_weights=False,
                          to_cpu=False,
                          return_pred=True):
    """
    一次 forward 同时获取模型输出与每层注意力权重。

    参数:
        model:             含 encoder / decoder 的 Transformer 模型
        x:                 模型输入 [B, L, ...]
        layer_names:       str / list / None
                           None → 自动枚举所有 self_attn / cross_attn
        use_causal_mask:   是否加因果 mask（必须与训练时一致！）
        average_attn_weights: False → [B,H,L,L];  True → [B,L,L]
        to_cpu:            hook 捕获是否搬到 CPU（推荐 False，避免 H2D 拷贝）
        return_pred:       True 时同时返回模型输出

    返回:
        (attn, pred) 或 attn
        attn: dict {层名: tensor}
    """
    device = next(model.parameters()).device
    seq_len = x.shape[1]
    mask = get_causal_mask(seq_len, device) if use_causal_mask else None

    # 自动枚举目标层
    if layer_names is None:
        layer_names = []
        enc = getattr(model, "encoder", None)
        if enc is not None:
            layer_names += [f"encoder.layers.{i}.self_attn"
                            for i in range(len(enc.layers))]
        dec = getattr(model, "decoder", None)
        if dec is not None:
            for i in range(len(dec.layers)):
                layer_names.append(f"decoder.layers.{i}.self_attn")
                if hasattr(dec.layers[i], "multihead_attn"):
                    layer_names.append(f"decoder.layers.{i}.multihead_attn")
    elif isinstance(layer_names, str):
        layer_names = [layer_names]

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            # ① hook 输入，拿 self_attn 的真实 x
            with RegHook(model, layers=layer_names,
                         inout="in", to_cpu=to_cpu) as rh:
                pred = _call_model(model, x, mask)
                # ② 从 rh 提取权重（内部重跑 mha, need_weights=True）
                attn = RegHook.get_attn_sys(
                    rh, model,
                    layers=layer_names,
                    average_attn_weights=average_attn_weights,
                    attn_mask=mask,              # 与 forward 保持一致
                )
    finally:
        if was_training:
            model.train()

    return (attn, pred) if return_pred else attn
def plot_attention(attn, batch_idx=0, suptitle="Self-Attention"):
    """
    attn: {层名: [B,H,L,L]}  或 单个 [B,H,L,L]
    每层调用 RegHook.plot_attn 画一张。
    """
    if isinstance(attn, torch.Tensor):
        RegHook.plot_attn(attn, batch_idx=batch_idx, title=suptitle)
        return

    for name, w in attn.items():
        # 若是 [B,L,L]（average=True），补一个头维方便统一绘制
        if w.dim() == 3:
            w = w.unsqueeze(1)
        RegHook.plot_attn(w, batch_idx=batch_idx, title=f"{suptitle}: {name}")
def attn_stats(attn, layer_name=None):
    """
    从权重直接反推"平均关注距离"（分析因果性/局部性）
    返回每头的平均关注距离 mean(|i-j|)。
    """
    w = attn[layer_name] if isinstance(attn, dict) else attn
    w = w.detach().cpu()                              # [B,H,L,L]
    L = w.size(-1)
    idx = torch.arange(L, dtype=torch.float)
    dist = (idx[:, None] - idx[None, :]).abs()        # [L,L]
    # 对 key 维加权平均
    mean_dist = (w * dist).sum(-1)                    # [B,H,L]
    return mean_dist.mean(0)                          # [H]
# 整个模型的shape信息
def _main_shape(v):
    """取"主"shape：tensor → shape；tuple/list → 第 0 个的 shape。"""
    if isinstance(v, torch.Tensor):
        return v.shape
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return _main_shape(v[0]) if len(v) else None
    return type(v).__name__
def _full_shape(v):
    """递归显示完整结构（self_attn_out 会显示 [shape, None]）。"""
    if isinstance(v, torch.Tensor):
        return v.shape
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [_full_shape(i) for i in v]
    if isinstance(v, dict):
        return {k: _full_shape(val) for k, val in v.items()}
    return type(v).__name__
def dump_model_shapes(model, x, *, to_cpu=False, show_full=False):
    """
    一次性打印：
      1) 按执行顺序的层名（每个模块一次，取 _out 形式）
      2) 各层输入 shape（按执行顺序）
      3) 各层输出 shape（按执行顺序）
      4) 所有参数（权重/bias）shape（按定义顺序）

    参数:
        model     : nn.Module
        x         : 模型输入，用于触发一次 forward
        to_cpu    : hook 捕获是否搬 CPU。默认 False，避免 H2D 拷贝
        show_full : False → 每层只显示主输出 shape（推荐，干净）
                    True  → 递归显示完整结构（能看到 self_attn_out 里的 None）
    返回:
        RegHook 实例（可继续用于 get_attn_sys 等）
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            with RegHook(model, inout="both", to_cpu=to_cpu) as rh:
                _ = model(x)
    finally:
        if was_training:
            model.train()

    inter   = rh.intermediate
    in_keys  = [k for k in inter if k.endswith("_in")]
    out_keys = [k for k in inter if k.endswith("_out")]
    fmt = _full_shape if show_full else _main_shape

    # ---------- 1) 层名 ----------
    print("=" * 70)
    print("1) 模型层名（按执行顺序）")
    print("=" * 70)
    for k in out_keys:
        print(f"{k!r},")

    # ---------- 2a) 各层输入 shape ----------
    print("\n" + "=" * 70)
    print("2a) 各层输入 shape")
    print("=" * 70)
    for k in in_keys:
        print(f"{k!r}, {fmt(inter[k])}")

    # ---------- 2b) 各层输出 shape ----------
    print("\n" + "=" * 70)
    print("2b) 各层输出 shape")
    print("=" * 70)
    for k in out_keys:
        print(f"{k!r}, {fmt(inter[k])}")

    # ---------- 3) 参数 shape ----------
    print("\n" + "=" * 70)
    print("3) 参数 shape（按定义顺序）")
    print("=" * 70)
    for name, p in model.named_parameters():
        print(f"{name!r}, {p.shape}")

    return rh

""" 
print("=== 实验 1: 拟合 sin(x) (对角线 Mask) ===")
# 1. 生成训练数据 (x 在 [-10, 10] 之间)
L = 200
x_train = torch.linspace(-10, 10, L).view(1, L, 1).to(device)  # [B=1, L=200, 1]
y_train = torch.sin(x_train)
# 2. 模型定义
class SinModel_Diag(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pe = XPosEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        emb = self.input_proj(x) + self.pe(x)
        x = self.encoder(emb, mask=mask)
        return self.output_proj(x)

# 生成模型实例
model1 = SinModel_Diag().to(device)
if os.path.exists("D:/pyprj/cv2/NeuralNetwork/sin_tf3.pth"):
    state_dict = torch.load('D:/pyprj/cv2/NeuralNetwork/sin_tf3.pth', map_location='cpu')
    model1.load_state_dict(state_dict)
else:
    train_model(model1, x_train, y_train, epochs=500, lr=1e-3, mask_fn=get_diag_mask)
    torch.save(model1.state_dict(), "D:/pyprj/cv2/NeuralNetwork/sin_tf3.pth")

# 4. 预测与绘图
# model1.eval()
# with torch.no_grad():
#     pred1 = model1(x_train, mask=get_diag_mask(L, device))

model1.eval()  # 切换到推理模式（防止 dropout 等干扰）
with torch.no_grad():  # 禁用梯度计算
    with RegHook(model=model1, inout='in') as rh: #layers='encoder.layers.0.self_attn', 
        pred1 = model1(x_train, mask=get_diag_mask(L, device))

embed()

attn = RegHook.get_attn_sys(model=model1,rh=rh,layers='encoder.layers.0.self_attn',attn_mask=get_diag_mask(L, device))
plot_heads(attn=attn['encoder.layers.0.self_attn'], batch_idx=0, title="Layer 0 Self-Attention")
# embed()

# L = 400
# x_train = torch.linspace(-10, 15, L).view(1, L, 1).to(device)  # [B=1, L=200, 1]
# y_train = torch.sin(x_train)
# pred1 = model1(x_train, mask=get_diag_mask(L, device))

plt.figure(figsize=(10, 4))
plt.plot(x_train[0,:,0].cpu(), y_train[0,:,0].cpu(), label='True sin(x)')
plt.plot(x_train[0,:,0].cpu(), pred1[0,:,0].detach().cpu(), '--', label='Pred')
plt.title("Exp 1: Fit within [-10, 10]"); plt.legend(); plt.show()
 """

"""
print("\n=== 实验 2：外推能力测试 ===")

# 1. 生成更宽范围的数据 (训练只在 [-5, 5]，测试在 [-10, 10])
L = 200
x_train_ext = torch.linspace(-5, 5, L).view(1, L, 1).to(device)
x_test_ext  = torch.linspace(-10, 10, L).view(1, L, 1).to(device)

class SinModel_Fourier(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        # ★ 关键：输入维度变成 3 (x, sin(x), cos(x))
        self.input_proj = nn.Linear(3, d_model) 
        self.pe = XPosEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1) # 1层就够
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        # 构造傅里叶特征
        feats = torch.cat([x, torch.sin(x), torch.cos(x)], dim=-1) # [B, L, 3]
        emb = self.input_proj(feats) + self.pe(x)
        x_out = self.encoder(emb, mask=mask)
        return self.output_proj(x_out)

# 2. 训练
y_train_ext = torch.sin(x_train_ext)
model2 = SinModel_Fourier().to(device)
# train_model(model2, x_train_ext, y_train_ext, epochs=500, lr=1e-3, mask_fn=get_diag_mask)


if os.path.exists("D:/pyprj/cv2/NeuralNetwork/sin_tf4.pth"):
    state_dict = torch.load('D:/pyprj/cv2/NeuralNetwork/sin_tf4.pth', map_location='cpu')
    model2.load_state_dict(state_dict)
else:
    train_model(model2, x_train_ext, y_train_ext, epochs=500, lr=1e-3, mask_fn=get_diag_mask)
    torch.save(model2.state_dict(), "D:/pyprj/cv2/NeuralNetwork/sin_tf4.pth")

# 4. 预测与绘图
# model1.eval()
# with torch.no_grad():
#     pred1 = model1(x_train, mask=get_diag_mask(L, device))

model2.eval()  # 切换到推理模式（防止 dropout 等干扰）
with torch.no_grad():  # 禁用梯度计算
    with RegHook(model=model2, layers='encoder.layers.0.self_attn', inout='in') as rh:
        pred2 = model2(x_test_ext, mask=get_diag_mask(L, device))

attn = RegHook.get_attn_sys(model=model2,rh=rh,layers='encoder.layers.0.self_attn')
plot_heads(attn=attn['encoder.layers.0.self_attn'], batch_idx=0, title="Layer 0 Self-Attention")
# embed()


# 3. 测试外推
# model2.eval()
# with torch.no_grad():
#     pred2 = model2(x_test_ext, mask=get_diag_mask(L, device))

plt.figure(figsize=(10, 4))
plt.plot(x_test_ext[0,:,0].cpu(), torch.sin(x_test_ext)[0,:,0].cpu(), label='True sin(x)')
plt.plot(x_test_ext[0,:,0].cpu(), pred2[0,:,0].cpu(), '--', label='Pred (Trained on [-5,5])')
plt.axvspan(-5, 5, color='gray', alpha=0.2, label='Train Zone')
plt.title("Exp 2: Extrapolate outside training zone"); plt.legend(); plt.show()
"""




print("\n=== 实验 3：时序预测 (Causal Mask) ===")
seq_len = 50
def sinusoidal_pos_emb(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)

class SinModel_Seq(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.register_buffer("pos_emb", sinusoidal_pos_emb(seq_len, d_model))   # ✅ 已修
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2,
                                           dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):
        emb = self.input_proj(x) + self.pos_emb
        x_out = self.encoder(emb, mask=mask)
        return self.output_proj(x_out[:, -1:, :]).squeeze(-1)



class MyFit():
    """全部使用二次项进行拟合, 根据最大值或最小值进行分段, 每段都使用二次项拟合"""
    def __init__(self,y,x=None,rsd=1e-6):
        if x is None:
            x = np.asarray(range(len(y)))
        else:
            x = MyFit._to_numpy(x)
        y = MyFit._to_numpy(y)
        self.rst = {"0":{"x":x,"y":y,"nm":"0","sn":np.asarray(range(len(y)))}}
        self.rsd = rsd
    
    @staticmethod
    def _to_numpy(A, force_float: bool = False) -> np.ndarray:
        if isinstance(A, torch.Tensor):
            arr = A.detach().cpu().numpy()
        elif isinstance(A, (pd.DataFrame, pd.Series)):
            arr = A.to_numpy()
        elif hasattr(A, "numpy"):
            arr = A.numpy()
        else:
            arr = np.asarray(A)
        # 遇到 object 尝试转为数值
        if arr.dtype.kind == "O":
            try:
                arr = arr.astype(np.float64)
            except (ValueError, TypeError) as e:
                raise TypeError(
                    f"Object dtype cannot be cast to numeric. "
                    f"Original type: {type(A)}, object array content sample: {arr[:5]}"
                ) from e
        if force_float:
            arr = arr.astype(np.float64, casting="safe")
        return arr
    @staticmethod
    def _biploy_ext_value(a, b, c):
        """根据二次多项式 y = a*x^2 + b*x + c 的系数, 求极值以及对应的 x """
        if a == 0:
            return None
            # raise ValueError("a 不能为 0，否则不是二次函数")
        x_ext = -b / (2 * a)
        y_ext = a * x_ext**2 + b * x_ext + c
        # 也可以写成：y_ext = np.polyval([a, b, c], x_ext)
        if a > 0:
            return x_ext, y_ext, None
        else:
            return x_ext, None, y_ext
    @staticmethod
    def _find_ext_x(y,x=None,w = None,sn = None):
        """功能: 找到拟合后的极值对应的本组内的序号,以便于对y进行split
        返回值: 
        x_ext_sn_ori: 拟合后极值y对应x 在原始数组中的位置
        x_ext_sn: 拟合后极值y对应x 在当前数组中的位置(序号)
        x_sn_ext: 最靠近拟合后的极值y, 对应真实的x值
        x_ext: 拟合函数极值对应的x拟合值: -b/2a
        """
        if x is None: x = np.asarray(range(len(y)))
        if sn is None : sn = np.asarray(range(len(y)))
        # if len(y) < 7: 应该在调用它的函数中判断 是否还需要进行拆分
        #     return None,None,None
        if w is None:
            w,r,*_ = np.linalg.lstsq(np.column_stack((x*x,x,np.ones_like(x) )),y )
        x_ext,y_min,y_max = MyFit._biploy_ext_value(*w)
        y_hat = np.column_stack((x*x,x,np.ones_like(x) ))@w
        if y_min is None : y_ext = y[np.argmax(y_hat)]; x_ext_sn = np.argmax(y_hat)
        if y_max is None : y_ext = y[np.argmin(y_hat)]; x_ext_sn = np.argmin(y_hat)
        
        if x_ext_sn + 1 < len(y) and x_ext_sn > 0:
            x_sn_ext = x[x_ext_sn - 1] if abs(x[x_ext_sn + 1] - x_ext) > abs(x[x_ext_sn - 1] - x_ext) else x[x_ext_sn + 1]
        elif x_ext_sn == 0:
            x_sn_ext = x[1]
        elif x_ext_sn + 1 == len(y):
            x_sn_ext = x[x_ext_sn - 1]
        
        return sn[x_ext_sn],x_ext_sn,x_sn_ext,x_ext
    def _split_x(self,nm):
        """dd是一个字典, 包含有x, y, nm, sn。
        功能: 根据y的长度和二次拟合的误差对数据进行拆分, 如果不能拆分，那么就补充系数和残差 
        """
        w,r,*_ = np.linalg.lstsq(np.column_stack((self.rst[nm]['x']**2,self.rst[nm]['x'],np.ones_like(self.rst[nm]['x']))),
                                 self.rst[nm]['y'] )
        self.rst[nm]['w'] = w
        self.rst[nm]['r'] = r
        if r <= self.rsd or len(self.rst[nm]['y'])<10:
            return None

        x_ext_sn_ori,x_ext_sn,x_sn_ext,x_ext = MyFit._find_ext_x(y=self.rst[nm]['y'],x=self.rst[nm]['x'],sn=self.rst[nm]['sn'],w=w)
        if len(self.rst[nm]['y']) - x_ext_sn < 11 or x_ext_sn < 10:
            return None
        rst2 = self.rst.pop(nm)
        
        self.rst[f"{rst2['nm']}0"] = {"x":rst2['x'][:x_ext_sn+1],
                                "y":rst2['y'][:x_ext_sn+1],
                                "sn":rst2['sn'][:x_ext_sn+1],
                                "nm":f"{rst2['nm']}0"}
        self.rst[f"{rst2['nm']}1"] = {"x":rst2['x'][x_ext_sn:],
                                "y":rst2['y'][x_ext_sn:],
                                "sn":rst2['sn'][x_ext_sn:],
                                "nm":f"{rst2['nm']}1"}
        return [f"{rst2['nm']}0",f"{rst2['nm']}1"]
    
    def train(self):
        arr = []
        arr2 = self._split_x("0")
        if arr2 is not None:
            arr2.extend(arr)
        arr = arr2
        while len(arr)>=1 :
            nm = arr[0]
            arr = arr[1:]

            arr2 = self._split_x(nm=nm )
            if arr2 is not None:
                arr2.extend(arr)
                arr = arr2
        return len(self.rst.keys())
    def plot_all(self):
        x = []
        y = []
        fig,axs = plt.subplots(1,1)
        for i in self.rst.keys():
            _ = axs.scatter(x=self.rst[i]['x'],y=np.column_stack((self.rst[i]['x']**2,self.rst[i]['x'],
                                                                  np.ones_like(self.rst[i]['x']) ))@self.rst[i]['w'] ,
                            label=self.rst[i]['nm'])
            _ = axs.scatter(x=self.rst[i]['x'],y=self.rst[i]['y'],label=f"{self.rst[i]['nm']}ori")
        plt.show()

def my_fit_biploy(x,y,target = 1e-6):
    def _biploy_ext_value(a, b, c):
        """根据二次多项式 y = a*x^2 + b*x + c 的系数，求极值，以及对应的 x。"""
        if a == 0:
            return None
            # raise ValueError("a 不能为 0，否则不是二次函数")
        x_ext = -b / (2 * a)
        y_ext = a * x_ext**2 + b * x_ext + c
        # 也可以写成：y_ext = np.polyval([a, b, c], x_ext)

        if a > 0:
            return x_ext, y_ext, None
        else:
            return x_ext, None, y_ext
    def _find_ext_x(y,x = None,w = None,sn = None):
        """找到模拟后的极值对应的本数组的序号,以便于对y进行split
        返回值: x_ext_sn_ori: 极值y对应x 在原始数组中的位置
        x_ext_sn: 极值y对应x 在当前数组中的位置
        x_sn_ext: 数据中真实的极值y 对应真实的x值
        x_ext: -b/2a
        """
        if x is None: x = np.asarray(range(len(y)))
        if sn is None : sn = np.asarray(range(len(y)))
        if len(y) < 7:
            return None,None,None
        if w is None:
            w,r,*_ = np.linalg.lstsq(np.column_stack((x*x,x,np.ones_like(x) )),y )
        x_ext,y_min,y_max = _biploy_ext_value(*w)
        y_hat = np.column_stack((x*x,x,np.ones_like(x) ))@w
        if y_min is None : y_ext = y[np.argmax(y_hat)]; x_ext_sn = np.argmax(y_hat)
        if y_max is None : y_ext = y[np.argmin(y_hat)]; x_ext_sn = np.argmin(y_hat)
        
        if x_ext_sn + 1 < len(y) and x_ext_sn > 0:
            x_sn_ext = x[x_ext_sn - 1] if abs(x[x_ext_sn + 1] - x_ext) > abs(x[x_ext_sn - 1] - x_ext) else x[x_ext_sn + 1]
        elif x_ext_sn == 0:
            x_sn_ext = x[1]
        elif x_ext_sn + 1 == len(y):
            x_sn_ext = x[x_ext_sn - 1]
        
        return sn[x_ext_sn],x_ext_sn,x_sn_ext,x_ext

    def _split_x(dd):
        """dd是一个字典, 包含有x, y, nm, sn。
        功能: 根据y的长度和二次拟合的误差对数据进行拆分, 如果不能拆分，那么就补充系数和残差 
        """
        
        if dd['x'] is None: dd['x'] = np.asarray(range(len(y)))
        if dd.get('sn') is None : dd['sn'] = np.asarray(range(len(y)))
        w,r,*_ = np.linalg.lstsq(np.column_stack((dd['x']**2,dd['x'],np.ones_like(dd['x']))),dd['y'] )
        dd['w'] = w
        dd['r'] = r
        if r <= target or len(dd['y'])<10:
            return {f"{dd['nm']}":dd}
        rst = {}
        x_ext_sn_ori,x_ext_sn,x_sn_ext,x_ext = _find_ext_x(y=dd['y'],x=dd['x'],sn=dd['sn'],w=w)
        if len(dd['y']) - x_ext_sn < 11 or x_ext_sn < 10:
            return {f"{dd['nm']}":dd}
        rst[f"{dd['nm']}_0"] = {"x":dd['x'][:x_ext_sn+1],
                                "y":dd['y'][:x_ext_sn+1],
                                "sn":dd['sn'][:x_ext_sn+1],
                                "nm":f"{dd['nm']}_0"}
        rst[f"{dd['nm']}_1"] = {"x":dd['x'][x_ext_sn:],
                                "y":dd['y'][x_ext_sn:],
                                "sn":dd['sn'][x_ext_sn:],
                                "nm":f"{dd['nm']}_1"}
        return rst
    
    x = _to_numpy(x).squeeze()
    y = _to_numpy(y).squeeze()
    rst = {"x":x,"y":y,"nm":"0","sn":np.asarray(range(len(y)))}
    
    rst = _split_x(rst)
    arr = list(rst.keys())

    while len(arr)>=1 :
        nm = arr[0]
        arr = arr[1:]
        
        rst2 = rst.pop(nm)
        rst2 = _split_x(rst2 )
        if len(rst2.keys()) == 1:
            rst[nm] = rst2[nm]
        elif len(rst2.keys()) >=2 :
            arr2 = list(rst2.keys())
            arr2.extend(arr)
            arr = arr2
            for i in rst2.keys():
                rst[i] = rst2[i]
    return rst
    # rst = {}
    # rsd = target + 1
    # while rsd > target and len(rst) <= len(y)//5:
    #     w,r,*_ = np.linalg.lstsq(np.column_stack((x*x,x,np.ones_like(x))),y)
    #     if r < target : continue
    #     y_hat = np.column_stack((x*x,x,np.ones_like(x)))@w
    #     rsd = y-y_hat
        
        
    #     y_max = np.max(y)
    #     y_min = np.min(y)
    
    
    # fig,axs = plt.subplots(1,1)
    # sca1 = axs.scatter(x=x,y=y)
    # sca2 = axs.scatter(x=x,y=y_hat)
    # sca3 = axs.scatter(x=x,y=rsd)
    # plt.show()
def plot_all(dd):
    x = []
    y = []
    fig,axs = plt.subplots(1,1)
    for i in dd.keys():
        _ = axs.scatter(x=dd[i]['x'],y=np.column_stack((dd[i]['x']**2,dd[i]['x'],np.ones_like(dd[i]['x']) ))@dd[i]['w'] ,label=dd[i]['nm'])
        _ = axs.scatter(x=dd[i]['x'],y=dd[i]['y'],label=f"{dd[i]['nm']}ori")
    
    plt.show()
        
df = pd.read_pickle("D:/pyprj/cv2/NeuralNetwork/sinAngle_20261127_02.pkl")
t = pd.to_numeric(df['x'], errors='coerce').values
y_seq = pd.to_numeric(df['angles'], errors='coerce').values
# rst = my_fit_biploy(x=t,y=y_seq)
# plot_all(rst)


# mfit = MyFit(y_seq,x=t)
# mfit.train()
list_num_hidden=[4,8,1]
list_act_funs = [MySinNet.sincos,MySinNet.sincos,MySinNet.no_active]
list_de_act_funs = [MySinNet.de_sincos,MySinNet.de_sincos,MySinNet.de_no_active]
lossFunc = MySinNet.loss_L2
deLossFunc = MySinNet.de_loss_L2

y_seq = y_seq[t<9.5]
t = t[t<9.5]

model = MySinNet(dim_in=1,list_num_hidden=list_num_hidden,list_act_funs=list_act_funs,
                 list_de_act_funs=list_de_act_funs,lossFunc=lossFunc,deLossFunc=deLossFunc) #,dimInFunc={0:[lambda x:x**2]}
model.train(data_train=t.reshape(-1,1),labs_train=y_seq.reshape(-1,1),batchSize=100,epoch=10)


y_hat,mid =  model.fead_forward(t.reshape(-1,1),laynames=[2])

fig,axs = plt.subplots(1,1)
sca1 = axs.scatter(x=t,y=y_seq)
sca2 = axs.scatter(x=t,y=y_hat)
plt.show()
embed()









def practise3():
    # 1. 生成时间序列数据 (输入序列模型)
    # 用前 50 个点，预测第 51 个点
    
    t = torch.linspace(0, 20 * np.pi, 500).to(device)
    y_seq = torch.sin(t)

    # 下面是重新构造的数据(sin(x) 与 x 的夹角)
    df = pd.read_pickle("D:/pyprj/cv2/NeuralNetwork/sinAngle_20261127_02.pkl")
    t = pd.to_numeric(df['x'], errors='coerce').values
    y_seq = pd.to_numeric(df['angles'], errors='coerce').values

    P = fit_polynomial(A=t,B=y_seq,degree=2)

    #下面代码是看升维后，和没有升维之间的差异
    t11 = t[:5]
    t12 = np.ones_like(t11)
    y1 = y_seq[:5]
    arr1 = np.column_stack((t11,t12,y1))
    Q1,R1 = np.linalg.qr(arr1)
    S1,sigma1,Vt1 = np.linalg.svd(arr1[:,:2])
    t21 = t[:6]
    t22 = np.ones_like(t21)
    y2 = y_seq[:6]
    arr2 = np.column_stack((t21,t22,y2))
    Q2,R2 = np.linalg.qr(arr2)
    S2,sigma2,Vt2 = np.linalg.svd(arr2[:,:2])
    embed()
    
    t = torch.tensor(t, dtype=torch.float32)
    y_seq = torch.tensor(y_seq, dtype=torch.float32)
    # 构造滑动窗口数据
    X_seq, Y_seq = [], []
    for i in range(len(y_seq) - seq_len):
        X_seq.append(y_seq[i:i+seq_len])
        Y_seq.append(y_seq[i+seq_len])
    X_seq = torch.stack(X_seq).unsqueeze(-1) # [N, 50, 1]
    Y_seq = torch.stack(Y_seq).unsqueeze(-1) # [N, 1]
    # 取前 400 个训练，后 50 个测试
    x_tr, y_tr = X_seq[:400].to(device), Y_seq[:400].to(device)
    x_te, y_te = X_seq[400:].to(device), Y_seq[400:].to(device)
    
    model3 = SinModel_Seq().to(device)
    optimizer = optim.Adam(model3.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    CKPT = "D:/pyprj/cv2/NeuralNetwork/sin_tf_attn.pth"     # ✅ 换名，强制重训
    if os.path.exists(CKPT):
        model3.load_state_dict(torch.load(CKPT, map_location=device))
        print("Loaded existing checkpoint:", CKPT)
    else:
        train_loader = DataLoader(TensorDataset(x_tr, y_tr),
                                batch_size=32, shuffle=True,
                                pin_memory=(device.type == "cuda"))
        print("Start training on", device)
        for epoch in range(1500):
            model3.train()
            total = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model3(xb), yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * xb.size(0)
            if (epoch + 1) % 100 == 0:
                avg = total / len(x_tr)
                print(f"Epoch {epoch+1} | Loss: {avg:.6f}")
                if avg < 0.01:
                    print("Converged, stop early.")
                    break
        torch.save(model3.state_dict(), CKPT)
        
    # model3.eval()  # 切换到推理模式（防止 dropout 等干扰）
    # with torch.no_grad():  # 禁用梯度计算
    #     with RegHook(model=model3, layers='encoder.layers.0.self_attn', inout='in') as rh:
    #         pred_te = model3(x_te, mask=get_causal_mask(seq_len, device))
    # 推理：也不加 mask
    model3.eval()
    with torch.no_grad():
        with RegHook(model=model3, inout='in') as rh: #layers=['encoder.layers.0.self_attn','output_proj'], 
            pred_te = model3(x_te)
    x_te_np = x_te.detach().numpy()
    x_te_np = x_te_np.squeeze()
    y_te_np = pred_te.detach().numpy().squeeze()
    # embed() # 主要验证预测的准确性。目前来看预测的准确性不行


    # rh = dump_model_shapes(model3, x_te)

    # attn = RegHook.get_attn_sys(model=model3,rh=rh,layers='encoder.layers.0.self_attn')
    # embed()
    # plot_heads(attn=attn['encoder.layers.0.self_attn'], batch_idx=0, title="Layer 0 Self-Attention")


    # 4. 测试
    # model3.eval()
    # with torch.no_grad():
    #     pred_te = model3(x_te, mask=get_causal_mask(seq_len, device))

    plt.figure(figsize=(10, 4))
    plt.plot(y_te.cpu().numpy(), label='True Future')
    plt.plot(pred_te.cpu().numpy(), '--', label='Predicted Future')
    plt.title("Exp 3: Sequence Prediction (Predict next step)"); plt.legend(); plt.show()




# =====================================================================
# rollout_utils.py —— 自回归滚动预测 / 外推 / 评估 / 微调 全套工具
# 无全局依赖，所有函数显式传参，main() 负责编排
# =====================================================================


# ---------------------------------------------------------------------
# 0. 因果 mask
# ---------------------------------------------------------------------
# def get_causal_mask(seq_len, device, dtype=torch.float32):
#     """加法 causal mask，上三角 -inf，其余 0。形状 [seq_len, seq_len]。"""
#     mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
#     return torch.triu(mask, diagonal=1)


# ---------------------------------------------------------------------
# 1. 核心：自回归滚动预测
# ---------------------------------------------------------------------
@torch.no_grad()
def rollout_forecast(model, seed_seq, steps, device, use_causal_mask=False):
    """
    给定长度 = seq_len 的种子序列，自回归预测 steps 步。
    参数:
        seed_seq: [L] 或 [B, L]
    返回:
        [B, steps] tensor(在 device 上)
    """
    was_training = model.training
    model.eval()

    if seed_seq.dim() == 1:
        seed_seq = seed_seq.unsqueeze(0)
    window = seed_seq.unsqueeze(-1).to(device).float()   # [B, L, 1]
    L = window.size(1)
    mask = get_causal_mask(L, device) if use_causal_mask else None

    preds = []
    for _ in range(steps):
        y_next = model(window, mask=mask)                # [B, 1]
        preds.append(y_next)
        window = torch.cat([window[:, 1:, :], y_next.unsqueeze(-1)], dim=1)

    if was_training:
        model.train()
    return torch.cat(preds, dim=1)                       # [B, steps]


# ---------------------------------------------------------------------
# 2. 单起点 Rollout 可视化（已修 broadcast）
# ---------------------------------------------------------------------
def plot_rollout(model, y, seq_len, start_idx, H, device,
                 use_causal_mask=False, title="自回归 Rollout"):
    """
    从 start_idx 开始做 H 步 rollout, 画真实值 vs 预测值 + 逐点误差。
    自动处理 y 长度不足的情况(H_eff = min(H, len(y)-start_idx))。
    返回: dict(pred_full, pred, truth, err, H, H_eff)
    """
    if start_idx - seq_len < 0:
        raise ValueError(f"start_idx={start_idx} 不足以提供 {seq_len} 个种子点")
    if start_idx >= len(y):
        raise ValueError(f"start_idx={start_idx} 已超出序列长度 {len(y)}")

    H_eff = min(H, len(y) - start_idx)                   # ← 修复关键
    if H_eff <= 0:
        raise ValueError("没有可对比的真实未来数据")

    seed = y[start_idx - seq_len: start_idx]
    truth = y[start_idx: start_idx + H_eff].cpu().numpy()

    pred_full = rollout_forecast(
        model, seed, H, device, use_causal_mask
    ).cpu().squeeze(0).numpy()                           # [H]
    pred = pred_full[:H_eff]                             # [H_eff]

    err = np.abs(pred - truth)
    err_cum = np.cumsum(err ** 2) / (np.arange(H_eff) + 1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(np.arange(H_eff), truth, label="True", lw=2)
    axes[0].plot(np.arange(H), pred_full, "--", label=f"Rollout H={H}", lw=1.5)
    axes[0].axvline(H_eff, color="gray", lw=0.8, ls=":",
                    label=f"true end (H_eff={H_eff})")
    axes[0].set_title(title)
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(err, color="crimson", lw=1)
    axes[1].set_ylabel("|error|"); axes[1].set_xlabel("horizon")
    axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.show()

    mse = float(np.mean((pred - truth) ** 2))
    print(f"[Rollout] H={H} H_eff={H_eff} MSE={mse:.6f} max_err={err.max():.6f}")
    return dict(pred_full=pred_full, pred=pred, truth=truth,
                err=err, err_cum=err_cum, H=H, H_eff=H_eff, mse=mse)


# ---------------------------------------------------------------------
# 3. 多起点评估：误差随 horizon 增长
# ---------------------------------------------------------------------
@torch.no_grad()
def multi_start_rollout_eval(model, y, seq_len, start_range, H, device,
                             use_causal_mask=False):
    """
    对每个起点 s ∈ start_range 做 H 步 rollout，返回逐点绝对误差 [K, H]。
    自动跳过越界起点。
    """
    errs = []
    for s in start_range:
        if s - seq_len < 0 or s + H > len(y):
            continue
        seed = y[s - seq_len:s]
        p = rollout_forecast(model, seed, H, device, use_causal_mask).squeeze(0)
        t = y[s:s + H].to(device)
        errs.append((p - t).abs().cpu().numpy())
    return np.stack(errs) if errs else np.zeros((0, H))


def plot_multi_rollout(errs, H, title="误差随预测步数增长"):
    """画多起点平均误差 + ±1 std 带。errs: [K, H]。"""
    if len(errs) == 0:
        print("[plot_multi_rollout] no valid start points, skip.")
        return
    mean_err, std_err = errs.mean(0), errs.std(0)
    plt.figure(figsize=(10, 3.5))
    plt.plot(mean_err, label=f"Mean |error| (K={len(errs)})")
    plt.fill_between(np.arange(H), mean_err - std_err, mean_err + std_err,
                     alpha=0.2, label="±1 std")
    plt.title(title); plt.xlabel("horizon"); plt.ylabel("|error|")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()


# ---------------------------------------------------------------------
# 4. 时间范围外推
# ---------------------------------------------------------------------
def plot_extrapolation(model, y, seq_len, H_ext, device,
                       use_causal_mask=False, title="范围外推"):
    """
    用 y 末尾 seq_len 个点当种子，自回归外推 H_ext 步并画图。
    """
    seed_ext = y[-seq_len:]
    pred_ext = rollout_forecast(
        model, seed_ext, H_ext, device, use_causal_mask
    ).cpu().squeeze(0).numpy()

    idx = np.arange(len(y))
    idx_ext = np.arange(len(y) - 1, len(y) + H_ext)

    plt.figure(figsize=(12, 4))
    plt.plot(idx, y.cpu().numpy(), label="known")
    plt.plot(idx_ext,
             np.concatenate([[y[-1].item()], pred_ext]),
             "--", label=f"extrapolated ({H_ext} steps)", lw=1.5)
    plt.axvline(len(y) - 1, color="gray", lw=0.8, label="known end")
    plt.title(title); plt.xlabel("index")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
    return pred_ext

# ---------------------------------------------------------------------
# 5. 单步 vs Rollout 对照报告
# ---------------------------------------------------------------------
@torch.no_grad()
def report_single_vs_rollout(model, x_te, y_te, errs_multi, H2):
    """打印单步 teacher-forcing MSE 与 rollout 平均绝对误差的对照。"""
    was_training = model.training
    model.eval()
    pred = model(x_te).cpu().squeeze(-1)
    true = y_te.cpu().squeeze(-1)
    mse_single = ((pred - true) ** 2).mean().item()
    if was_training:
        model.train()

    print("=" * 60)
    print(f"单步 (teacher forcing) MSE : {mse_single:.6f}")
    if len(errs_multi) > 0:
        print(f"Rollout H={H2} 平均绝对误差  : {errs_multi.mean():.6f}")
    print("=" * 60)
    return dict(mse_single=mse_single,rollout_mae=float(errs_multi.mean()) if len(errs_multi) else None)


# ---------------------------------------------------------------------
# 6. 可选: Rollout 数据增强微调
# ---------------------------------------------------------------------

def finetune_with_rollout(model, y, seq_len, H, device,epochs=50, lr=5e-4, use_causal_mask=False,max_samples=200):
    """
    用模型自身 rollout 生成 (输入, 目标) 对微调，缓解长程漂移。
    返回微调后的 model(原地修改)。
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    step = max(1, (len(y) - 2 * seq_len) // max_samples)
    starts = list(range(seq_len, len(y) - H - seq_len, step))
    Xs, Ys = [], []
    model.eval()
    with torch.no_grad():
        for s in starts:
            seed = y[s - seq_len:s]
            rollout = rollout_forecast(model, seed, H, device, use_causal_mask)
            seq = torch.cat([seed.unsqueeze(0), rollout], dim=1)   # [1, L+H]
            for j in range(H):
                Xs.append(seq[:, j:j + seq_len, :])
                Ys.append(seq[:, j + seq_len:j + seq_len + 1].squeeze(0))
    if not Xs:
        print("[finetune] no rollout samples, skip.")
        return model
    X = torch.cat(Xs, 0)      # [K, L, 1]
    Y = torch.cat(Ys, 0)      # [K, 1]
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, Y), batch_size=64, shuffle=True)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * xb.size(0)
        if (ep + 1) % 10 == 0:
            print(f"[finetune] epoch {ep+1} | loss {tot/len(Xs):.6f}")
    model.eval()
    return model

# ---------------------------------------------------------------------
# 7. 单一入口：主程序只做编排
# ---------------------------------------------------------------------
def run_all(model, y, x_te, y_te, seq_len, device):
    """一键跑完：单起点 rollout → 多起点评估 → 外推 → 对照报告。"""
    # 2. 单起点
    plot_rollout(model, y, seq_len,
                 start_idx=400, H=200, device=device)

    # 3. 多起点
    test_starts = list(range(410, 460, 10))
    H2 = 100
    errs = multi_start_rollout_eval(model, y, seq_len, test_starts, H2, device)
    plot_multi_rollout(errs, H2)

    # 4. 外推
    plot_extrapolation(model, y, seq_len, H_ext=300, device=device)

    # 5. 对照
    report_single_vs_rollout(model, x_te, y_te, errs, H2)

    return dict(errs_multi=errs, H2=H2)


# 主程序（在原脚本末尾这样调用即可）
if __name__ == "__main__":
    pass
    # 假设 model3 / y_seq / x_te / y_te / seq_len / device 均已就绪
    # embed()
    # run_all(model3, y_seq, x_te, y_te, seq_len, device)
    
    # 如需微调再测：
    # model3 = finetune_with_rollout(model3, y_seq, seq_len, H=100,
    #                                device=device, epochs=50)
    # run_all(model3, y_seq, x_te, y_te, seq_len, device)
