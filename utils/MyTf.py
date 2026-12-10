import pandas as pd
import numpy as np
import weakref
import torch
import torch.nn.functional as F
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.interpolate import PchipInterpolator, CubicSpline

import matplotlib.pyplot as plt

class RegHook:
    """查看神经网络 model 运行时的输入输出数据, 或查看参数和梯度。
    使用方法：
    with RegHook(model, layers=[0, 3, 7], to_cpu=False) as rh:
        out = model(x)
        print(rh.intermediate.keys())
        params_info = RegHook.collect_param_and_grad(model)
    参数layers 也可以使用: 'encoder.layers.1.norm2'
    获取注意力权重: 用法见get_attn_sys 函数说明
    绘制注意权重 : plot_attn 函数
    """
    def __init__(self, model, layers=None, *, to_cpu=True,
                 name_prefix="layer", inout="out"):
        self.handles = []
        self.intermediate = {}
        self.to_cpu = to_cpu
        self._closed = False

        if inout not in ("in", "out", "both"):
            raise ValueError(
                f"inout must be 'in', 'out', or 'both', got {inout!r}"
            )
        self.inout = inout

        # layers 支持 int(索引) / str(完整路径名) / 集合 / None
        if layers is None:
            target = None
        elif isinstance(layers, (int, str)):
            target = {layers}
        elif isinstance(layers, (list, tuple, set)):
            target = set(layers)
        else:
            raise TypeError(
                "layers must be int / str / list / tuple / set / None"
            )

        # 同时拿到 (name, idx, module)
        if hasattr(model, "net"):
            items = [(f"net.{i}", i, m) for i, m in enumerate(model.net)]
        else:
            items = [(n, i, m) for i, (n, m) in enumerate(model.named_modules())]

        for name, idx, layer in items:
            # 筛选：int 匹配 idx，str 匹配 name
            if target is not None and idx not in target and name not in target:
                continue

            cls_name = (layer._get_name()
                        if hasattr(layer, "_get_name")
                        else type(layer).__name__)

            # 根模块 name 为空字符串，退化为旧格式
            key_base = name if name else f"{name_prefix}_{idx}_{cls_name}"

            if self.inout in ("in", "both"):
                self.handles.append(layer.register_forward_pre_hook(self._make_pre_hook(key_base)))
            if self.inout in ("out", "both"):
                self.handles.append(layer.register_forward_hook(self._make_post_hook(key_base)))
            # self.handles.append(layer.register_forward_hook(self._make_hook(key_base)) )
    # ---- hook 相关 ----
    def _make_hook(self, key_base):
        ref = weakref.ref(self)
        def hook(module, inp, out):
            obj = ref()
            if obj is None or obj._closed:
                return
            if obj.inout in ("in", "both"):
                obj.intermediate[f"{key_base}_in"] = obj._pack(inp)
            if obj.inout in ("out", "both"):
                obj.intermediate[f"{key_base}_out"] = obj._pack(out)
        return hook
    def _make_pre_hook(self, key_base):
        ref = weakref.ref(self)
        def hook(module, inp):
            obj = ref()
            if obj is None or obj._closed:
                return
            obj.intermediate[f"{key_base}_in"] = obj._pack(inp)
        return hook
    def _make_post_hook(self, key_base):
        ref = weakref.ref(self)
        def hook(module, inp, out):
            obj = ref()
            if obj is None or obj._closed:
                return
            obj.intermediate[f"{key_base}_out"] = obj._pack(out)
        return hook

    def _pack(self, out):
        if isinstance(out, torch.Tensor):
            t = out.detach()
            return t.cpu() if self.to_cpu else t.clone()
        if isinstance(out, (list, tuple)):
            return type(out)(self._pack(o) for o in out)
        if isinstance(out, dict):
            return {k: self._pack(v) for k, v in out.items()}
        return out

    # ---- 生命周期 ----
    def close_handle(self):
        if self._closed:
            return
        self._closed = True
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close_handle()

    def __del__(self):
        try:
            self.close_handle()
        except Exception:
            pass

    # ---- 参数 / 梯度 ----
    @staticmethod
    def collect_param_and_grad(model, *, layers=None, with_grad_norm=True):
        """收集参数和梯度。
        Args:
            model: 目标模型
            layers:
                - None: 收集全部参数(默认，行为不变)
                - str: 只收集该层(含其所有子层)的参数，如 "encoder.layers.0"
                - list/tuple/set: 收集多个层的参数
            with_grad_norm: 是否计算 grad 的 L2 范数
        """
        # 规范化 layers
        if layers is None:
            target = None
        elif isinstance(layers, str):
            target = {layers}
        elif isinstance(layers, (list, tuple, set)):
            target = set(layers)
        else:
            raise TypeError("layers must be str / list / tuple / set / None")

        def _match(name):
            if target is None:
                return True
            # 精确匹配 "output_proj" 本身（理论上参数不会正好是层名）
            # 或前缀匹配 "output_proj.weight" / "output_proj.bias"
            for t in target:
                if name == t or name.startswith(t + "."):
                    return True
            return False

        info = {}
        for name, p in model.named_parameters():
            if not _match(name):
                continue
            grad = p.grad
            info[name] = {
                "param_data": p.detach().clone(),
                "grad": grad.detach().clone() if grad is not None else None,
                "grad_norm": (grad.norm().item()
                            if (with_grad_norm and grad is not None) else None),
                "shape": tuple(p.shape),
            }
        return info
    @staticmethod
    def get_attn_man(mha, x):
        """
        mha: nn.MultiheadAttention (batch_first=True) # model1.encoder.layers[i].self_attn
        x  : [B, L, E]  #为了获取正确的输入, 需要使用RegHook来获取真实的输入。
        返回每头的 Q, K, V, 注意力权重
        """
        B, L, E = x.shape
        H  = mha.num_heads
        Dh = E // H
        assert E == mha.embed_dim

        # 1) 取出合并的 QKV 权重和 bias
        W = mha.in_proj_weight          # [3E, E]
        b = mha.in_proj_bias            # [3E]
        Wq, Wk, Wv = W.chunk(3, dim=0)  # 各 [E, E]
        bq, bk, bv = b.chunk(3, dim=0)  # 各 [E]

        # 2) 线性投影
        q = F.linear(x, Wq, bq)         # [B, L, E]
        k = F.linear(x, Wk, bk)
        v = F.linear(x, Wv, bv)

        # 3) 拆头
        def reshape(t):
            return t.view(B, L, H, Dh).transpose(1, 2)   # [B, H, L, Dh]

        q_h, k_h, v_h = reshape(q), reshape(k), reshape(v)

        # 4) 每头注意力
        scale  = Dh ** 0.5
        scores = (q_h @ k_h.transpose(-2, -1)) / scale   # [B, H, L, L]
        attn   = scores.softmax(dim=-1)                  # [B, H, L, L]
        return q_h, k_h, v_h, attn
    @staticmethod
    def get_attn_sys(rh=None, model=None,layers=None, *, x=None, 
                    average_attn_weights=False,
                    key_padding_mask=None,
                    attn_mask=None,
                    return_output=False,
                    preserve_train_state=True):
        """提取 Transformer 每层注意力权重。
        ── 用法 A(推荐, 从已有 RegHook 提取，不重复 forward)──
            targets = [f"encoder.layers.{i}.self_attn" for i in range(model.encoder.num_layers)]
            with RegHook(model, layers=targets, inout="in", to_cpu=False) as rh:
                model(x)
                attn = RegHook.get_attn_sys(rh, model=model)
            # attn = {"encoder.layers.0.self_attn": [B,H,L,L], ...}

        ── 用法 B(便捷, 内部用 RegHook 跑一次 forward) ──
            attn = RegHook.get_attn_sys(model=model1, x=x,layers="encoder.layers.0.self_attn")
        Args:
            rh:  RegHook 实例, forward 已运行, inout 需包含 'in',
                且 layers 覆盖所有需要的 self_attn / multihead_attn。
                提供后 x 被忽略，不再重跑 forward。
            model: 模型对象（两个用法都必传，用于取 mha 模块引用）。
            x:   model 的输入（仅用法 B 使用）。
            layers: str/list/tuple/set/None, 仅筛选层,语义同 RegHook。
            average_attn_weights: False → [B,H,L,L]; True → [B,L,L]。
            key_padding_mask: 透传给 mha。
            return_output: True 时返回 (attn_out, attn_w)，否则仅返回 attn_w。
            preserve_train_state: 用法 B 下是否恢复 model 的 train 状态。

        Returns:
            dict: {层名: attn_w} 或 {层名: (attn_out, attn_w)}
        """
        if model is None:
            raise ValueError("model 必传")
        if rh is None and x is None:
            raise ValueError("必须提供 rh, 或提供 x(内部跑 forward)")

        # 1) 候选 attention 模块
        candidates = []
        encd = getattr(model, "encoder", None)
        if encd is not None:
            for i, layer in enumerate(encd.layers):
                candidates.append((f"encoder.layers.{i}.self_attn",layer.self_attn, "self"))
        decd = getattr(model, "decoder", None)
        if decd is not None:
            for i, layer in enumerate(decd.layers):
                candidates.append((f"decoder.layers.{i}.self_attn",layer.self_attn, "self"))
                if hasattr(layer, "multihead_attn"):
                    candidates.append((f"decoder.layers.{i}.multihead_attn",layer.multihead_attn, "cross"))

        # 2) 层筛选
        if layers is not None:
            if isinstance(layers, str):
                target = {layers}
            elif isinstance(layers, (list, tuple, set)):
                target = set(layers)
            else:
                raise TypeError("layers must be str/list/tuple/set/None")

            def _pick(name):
                return any(name == t or name.startswith(t + ".")
                        for t in target)
            candidates = [c for c in candidates if _pick(c[0])]

        if not candidates:
            return {}

        # 3) 准备 rh（数据源）
        if rh is None:
            # 用法 B：内部用 RegHook 抓一次
            target_layers = [n for n, _, _ in candidates]
            was_training = model.training
            try:
                with RegHook(model, layers=target_layers, inout="in",
                            to_cpu=False) as _rh:
                    with torch.no_grad():
                        model.eval()      # 避免 forward 阶段 dropout 污染
                        _ = model(x)
            finally:
                if preserve_train_state:
                    model.train(was_training)
            rh = _rh
        else:
            # 用法 A：检查 rh 是否覆盖了所有候选层
            missing = [n for n, _, _ in candidates
                    if f"{n}_in" not in rh.intermediate]
            if missing:
                raise KeyError(
                    f"rh.intermediate 缺少以下层的输入: {missing}。"
                    f"请确保创建 RegHook 时 inout='in' 或 'both'，"
                    f"且 layers 覆盖这些层。"
                )

        # 4) 从 rh 提取输入，算注意力
        def _run(m, q, k=None, v=None):
            k = q if k is None else k
            v = k if v is None else v

            # 设备对齐：rh 里可能是 CPU 数据（to_cpu=True 时）
            dev = m.in_proj_weight.device
            orig_dev = q.device
            q = q.to(dev) if q.device != dev else q
            k = k.to(dev) if k.device != dev else k
            v = v.to(dev) if v.device != dev else v

            # 临时 eval，避免 attention dropout 污染结果
            was_train = m.training
            m.eval()
            try:
                with torch.no_grad():
                    out, w = m(
                        q, k, v,
                        need_weights=True,
                        average_attn_weights=average_attn_weights,
                        key_padding_mask=key_padding_mask,
                        attn_mask=attn_mask,        # <--- 新增这一行
                    )
            finally:
                m.train(was_train)

            if orig_dev != dev:
                out = out.to(orig_dev)
                w = w.to(orig_dev)
            return (out, w) if return_output else w

        rst = {}
        for name, m, kind in candidates:
            inp = rh.intermediate[f"{name}_in"]
            if kind == "self":
                q = inp[0]
                rst[name] = _run(m, q)
            else:                    # cross: inp = (q, memory, ...)
                q, mem = inp[0], inp[1]
                rst[name] = _run(m, q, k=mem, v=mem)
        return rst
    @staticmethod
    def get_attn_one(mha, x, *, average_attn_weights=False,
                    key_padding_mask=None, return_output=False):
        """对单个 MultiheadAttention 用给定输入算注意力权重。
        使用：
        w = RegHook.get_attn_one(
            model1.encoder.layers[0].self_attn,
            rh2.intermediate['encoder.layers.0.self_attn_in'][0],
            )
        """
        was_train = mha.training
        mha.eval()
        try:
            with torch.no_grad():
                out, w = mha(
                    x, x, x,
                    need_weights=True,
                    average_attn_weights=average_attn_weights,
                    key_padding_mask=key_padding_mask,
                )
        finally:
            mha.train(was_train)
        return (out, w) if return_output else w
    @staticmethod
    def plot_attn(attn, batch_idx=0, title=""):
        """绘制第batch_idx 批次的 的注意力权重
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

class LinearSimCurve():
    def __init__(self,x,y):
        self.x = x
        self.y = y
    def _segment_angles(self,x, y):
        """每个相邻点连线的角度（度），长度 n-1。theta[i] 对应点 i -> i+1。"""
        dx, dy = np.diff(x), np.diff(y)
        with np.errstate(divide="ignore", invalid="ignore"):
            theta = np.degrees(np.arctan2(dy, dx))
        return np.where(np.isfinite(theta), theta, 0.0)

    def _make_segments(self,theta, threshold, mode="cumulative", min_seg_len=2):
        """按角度变化切段，返回 inclusive 点区间 [(s, e), ...]，相邻段共享切点。"""
        n = len(theta) + 1
        if len(theta) == 0:
            return [(0, n - 1)]

        cuts = [0]
        if mode == "adjacent":
            for i in range(1, len(theta)):
                if abs(theta[i] - theta[i - 1]) > threshold:
                    cuts.append(i)
        elif mode == "cumulative":
            seg_min = seg_max = theta[0]
            for i in range(1, len(theta)):
                new_min = min(seg_min, theta[i])
                new_max = max(seg_max, theta[i])
                if new_max - new_min > threshold:
                    cuts.append(i)
                    seg_min = seg_max = theta[i]
                else:
                    seg_min, seg_max = new_min, new_max
        else:
            raise ValueError(f"未知 mode: {mode!r}")
        cuts.append(n - 1)

        segs = [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]

        changed = True
        while changed:
            changed = False
            for k, (s, e) in enumerate(segs):
                if e - s + 1 < min_seg_len:
                    if k > 0:
                        segs[k - 1] = (segs[k - 1][0], e)
                        segs.pop(k)
                    elif k < len(segs) - 1:
                        segs[k] = (s, segs[k + 1][1])
                        segs.pop(k + 1)
                    changed = True
                    break
        return segs

    def segmented_linear_regression(self,
        x, y,
        angle_diff_deg=10.0,
        angle_mode="cumulative",
        mse_threshold=0.01,
        max_iter=100,
        shrink_factor=0.8,
        min_angle_diff_deg=1e-4,
        min_seg_len=2,
        debug=False, 
    ):
        """
        分段线性回归（按角度变化切段）

        参数
        ----
        angle_diff_deg     : 初始角度阈值（度），触发切段
        angle_mode         : "cumulative" (默认) 段内角度极差 max-min > 阈值 → 切
                            "adjacent"          |θ[i]-θ[i-1]| > 阈值 → 切
        mse_threshold      : 目标整体 MSE; 不达标则 shrink_factor 缩阈值重来
        max_iter           : 最多迭代轮数
        shrink_factor      : 阈值每轮收缩比例 (0,1)
        min_angle_diff_deg : 阈值下限，低于此值停止
        min_seg_len        : 每段最少点数，过短段自动合并
        debug              : False → 只返回 {y_hat, mse}
                            True  → 返回完整诊断信息

        返回
        ----
        debug=False:
            {"y_hat": ndarray, "mse": float}
        debug=True:
            {"y_hat", "mse", "segments", "angle_diff_threshold_deg",
            "n_iterations", "converged", "target_mse", "angle_mode", "history"}
        angle_diff_threshold_deg: 最终生效的角度阈值(可能经过若干次收缩)
        n_iterations: 实际迭代轮数(1 表示一次就达标)
        converged: 是否在 max_iter 内达到 mse_threshold
        target_mse: 用户设定的目标 MSE(回显, 方便日志)
        angle_mode: 回显本次使用的切段模式
        history: 每轮 {iteration, angle_diff_threshold_deg, n_segments, mse}，画"阈值-段数-MSE 收敛曲线"很方便
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("x, y 需等长且至少 2 个点")
        if angle_mode not in ("cumulative", "adjacent"):
            raise ValueError("angle_mode 必须为 'cumulative' 或 'adjacent'")

        theta = self._segment_angles(x, y)
        history, best, y_hat_best = [], None, None
        threshold = float(angle_diff_deg)
        converged = False

        for it in range(max_iter):
            segs = self._make_segments(theta, threshold, angle_mode, min_seg_len)

            fits = []
            y_hat = np.full_like(y, np.nan)
            for idx, (s, e) in enumerate(segs):
                xs, ys = x[s:e + 1], y[s:e + 1]
                if len(xs) >= 2:
                    a, b = np.polyfit(xs, ys, 1)
                else:
                    a, b = 0.0, float(ys.mean())
                y_hat[s:e + 1] = a * xs + b          # 共享切点由后一段覆盖
                fits.append({
                    "index": idx, "start": int(s), "end": int(e),
                    "n_points": int(e - s + 1),
                    "slope": float(a), "intercept": float(b),
                    "angle_deg": float(np.degrees(np.arctan(a))),
                })

            mse = float(np.mean((y - y_hat) ** 2))
            history.append({
                "iteration": it, "angle_diff_threshold_deg": threshold,
                "n_segments": len(segs), "mse": mse,
            })

            if best is None or mse < best["mse"]:
                best = {
                    "mse": mse, "segments": fits,
                    "angle_diff_threshold_deg": threshold,
                    "n_iterations": it + 1,
                }
                y_hat_best = y_hat.copy()

            if mse <= mse_threshold:
                converged = True
                break

            threshold *= shrink_factor
            if threshold < min_angle_diff_deg:
                break

        if not debug:
            return {"y_hat": y_hat_best, "mse": best["mse"]}
        return {
            **best,
            "y_hat": y_hat_best,
            "converged": converged,
            "target_mse": mse_threshold,
            "angle_mode": angle_mode,
            "history": history,
        }

class MyNNet():
    """自定义神经网络, init中构建了网络"""
    def __init__(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc,deLossFunc,tfOneHot=False):
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        _ = self.bulid_net(dim_in=dim_in,list_num_hidden=list_num_hidden,list_act_funs=list_act_funs,
                           list_de_act_funs=list_de_act_funs)
    @staticmethod
    def sigmod(z):
        h = 1./(1+np.exp(-z))
        return h
    @staticmethod
    def de_sigmoid(z,h):
        return h*(1-h)
    @staticmethod
    def relu(z):
        h = np.maximum(z, 0)
        return h
    @staticmethod
    def de_relu(z,h):
        z[z <= 0] = 0
        z[z > 0] = 1.0
        return z
    @staticmethod
    def no_active(z):
        h = z
        return h
    @staticmethod
    def de_no_active(z,h):
        return np.ones(h.shape)
    @staticmethod
    def loss_L2(o,lab):
        diff = lab-o
        sqrDiff = diff ** 2
        return 0.5*np.sum(sqrDiff)
    @staticmethod
    def de_loss_L2(o,lab):
        return o-lab
    @staticmethod
    def loss_CE(o,lab):    
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        loss_ce = np.sum(-lab*np.log(p))
        return loss_ce
    @staticmethod
    def de_loss_CE(o,lab):
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        return p-lab
    @staticmethod
    def tfOneHot(x):
        """
        将一维类别数据转换为 one-hot 编码。
        参数: x : list / tuple / 1-D numpy.ndarray / pandas.Series
        返回: np.ndarray, shape=(len(x), n_categories), dtype=int
        """
        # 1. 统一转成一维 values
        if isinstance(x, pd.Series):
            values = x.tolist()
        elif isinstance(x, np.ndarray):
            if x.ndim != 1:
                raise ValueError("x 必须是一维数组")
            values = x.tolist()
        else:
            values = list(x)
        uniValues = np.unique(values)
        # 2. 检查空值
        # for i, v in enumerate(values):
        i = np.where(np.isnan(uniValues))
        if len(np.array(i).ravel()) >= 1:
            raise ValueError(f"转onehot的数据中存在空值")

        # 3. 输入的数据长度为0
        if len(values) == 0: return np.asarray([])

        # 4. 判断是否全部为数值型
        all_numeric = isinstance(uniValues, (np.integer, np.floating))
        # all_numeric = all(_is_numeric(v) for v in values)

        # 5. 得到排序后的唯一类别
        # uniValues = set(values)

        if all_numeric:
            # 数值型：按数值升序
            categories = sorted(uniValues)
        else:
            # 非数值型：按字典序；若混合类型不可比较，用 str 兜底
            try:
                categories = sorted(uniValues)
            except TypeError:
                categories = sorted(uniValues, key=lambda v: str(v))

        # 6. 建立类别到列索引的映射
        category_to_index = {c: i for i, c in enumerate(categories)}

        # 7. 生成 one-hot 矩阵
        out = np.zeros((len(values), len(categories)), dtype=int)
        for row, v in enumerate(values):
            out[row, category_to_index[v]] = 1
        return out
    def test_category_acc(self,datas,labs_true):
        output = self.fead_forward(datas)
        lab_det = np.argmax(output,axis=1)
        labs_true = np.argmax(labs_true,axis=1) 
        N_error = np.where(np.abs(labs_true-lab_det)>0)[0].shape[0]
    
        error_rate = N_error/np.shape(datas)[0]
        return error_rate
    def bulid_net(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs):
        """构建整个网络到layers中
        dim_in: 输入数据的维度(列数); list_num_hidden: 数组,每一层的神经元个数;
        list_act_funs: 数组, 每一层的激活函数; list_de_act_funs: 数组，每一层激活函数的返向传播函数
        返回: 网络层数"""
        # 逐层的进行网络构建
        for i in range(len(list_num_hidden)):
            layer = {}
            # 定义每一层的权重
            if i ==0:
                # layer["w"]= 0.2*np.random.randn(dim_in,list_num_hidden[i])-0.1 # 用sigmoid激活函数
                layer["w"]= 0.01*np.random.randn(dim_in,list_num_hidden[i])  # 用relu 激活函数
            else:
                # layer["w"]= 0.2*np.random.randn(list_num_hidden[i-1],list_num_hidden[i])-0.1 # 用sigmoid激活函数
                layer["w"]= 0.01*np.random.randn(list_num_hidden[i-1],list_num_hidden[i]) # 用relu 激活函数
            
            # 定义每一层的偏置
            layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
            layer["act_fun"]= list_act_funs[i]
            layer["de_act_fun"]= list_de_act_funs[i]
            # layers.append(layer)
            self.layers[i] = layer
        return len(self.layers.keys())
    def fead_forward(self,datas,laynames=None):
        """前向传播, 返回最后结果和对应层的输入
        datas:第一层的输入; laynames: 需要返回输入的中间层(all,表示返回所有层)"""
        # input_layers = []
        # input_acfun = []
        midValue = {} #中间层的所有输入。
        
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)
        for i,v in enumerate(arr):
            layer = self.layers[i]
            if i == 0:
                inputs = datas
                z = np.dot(inputs,layer["w"]) + layer["b"]
                h = layer['act_fun'](z)
                # input_layers.append(inputs)
                # input_acfun.append(z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
            else:
                inputs = h
                z = np.dot(inputs,layer["w"])+ layer["b"]
                h = layer['act_fun'](z)
                # input_layers.append(inputs)
                # input_acfun.append(z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
        return h,midValue
    def back_boardcast(self,datas,labs,alpha=0.01):
        """返向传播, 计算损失, 梯度, 更新参数
        datas: 输入的x; labs: 输入的y; alpha: 更新步长系数
        返回: 上次前向传播的loss
        """
        N,D = np.shape(datas)
        # 进行前馈操作
        output,midIn = self.fead_forward(datas,laynames='all')
        # output = self.fead_forward(datas)
        # 计算 loss
        loss = self.lossFunc(output,labs)
        #从后向前计算
        deltas0 = self.deLossFunc(output,labs)
        # 从后向前计算误差
        deltas =[]
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)[::-1]
        for i,v in enumerate(arr):
            if i ==0:
                h = output
                z = midIn[v]['actIn']  
                delta = deltas0*self.layers[v]["de_act_fun"](z,h)
            else:
                h = midIn[v+1]['netIn']
                z = midIn[v]['actIn']  
                # print(layers[index]["de_act_fun"](z,h)[1])
                delta = np.dot(delta,self.layers[v+1]["w"].T)*self.layers[v]["de_act_fun"](z,h)
            deltas.insert(0,delta)
        
        # 利用误差 对每一层的权重进行修成
        arr = np.asarray(list(self.layers.keys()))
        for i,v in enumerate(arr):
            # 计算 dw 与 db
            dw = np.dot(midIn[v]['netIn'].T,deltas[v])
            db = np.sum(deltas[v],axis=0,keepdims=True)
            # 梯度下降
            self.layers[v]["w"] = self.layers[v]["w"] - alpha*dw
            self.layers[v]["b"] = self.layers[v]["b"] - alpha*db
        return loss,output
    def train(self,data_train,labs_train,epoch=500,batchSize=10):
        N,dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MyNNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train
        # 准备 bulid_net
        # list_num_hidden=[4,4,3]
        # list_act_funs = [relu,relu,no_active] #[relu,relu,relu,relu,no_active]   #[relu,relu,no_active]  sigmod
        # list_de_act_funs= [de_relu,de_relu,de_no_active] #[de_relu,de_relu,de_relu,de_relu,de_no_active]    #[de_relu,de_relu,de_no_active] de_sigmoid
        
        # 定义损失函数
        # loss_fun = MyNNet.loss_L2 #loss_CE
        # de_loss_fun = MyNNet.de_loss_L2 #de_loss_CE
        # _ = self.bulid_net(dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc=loss_fun,deLossFunc=de_loss_fun)
        
        
        # 进行训练
        # n_epoch = 200
        # batchsize =4
        N_batch = N//batchSize
        for i in range(epoch):
            # 数据打乱
            rand_index  = np.random.permutation(N).tolist()
            # 每个batch 更新一下weight
            loss_sum =0
            for j in range(N_batch):
                index = rand_index[j*batchSize:(j+1)*batchSize]
                batch_datas = data_train[index]
                batch_labs = lab_train_onehot[index]
                loss,output = self.back_boardcast(batch_datas,batch_labs,alpha=0.01)
                loss_sum = loss_sum+loss
                
            if self.tfOneHot == True and i%100 == 0:
                output,_ = self.fead_forward(datas=data_train)
                y_hat = np.argmax(output,axis=1)
                y = np.argmax(labs_train,axis=1)
                print(f"epoch {i}: loss: {loss}, accuracy: {np.sum(y_hat==y)}")
            elif i%100 == 0 and self.tfOneHot == False:
                print(f"epoch {i}: loss: {loss}")
        return loss_sum
            # error = self.test_accuracy(data_train,lab_train_onehot,layers)
            # print("epoch %d  error  %.2f%%  loss_all %.2f"%(i,error*100,loss_sum))

class MySinNet():
    """使用三角函数作为激活函数, 注意原始的X和 原始的Y都是N*M的矩阵"""
    def __init__(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc,deLossFunc,tfOneHot=False,dimInFunc=None):
        """dim_in: 原始输入数据的维度(列数); list_num_hidden: 数组,每层的维度(列数); 
        list_act_funs: 数组,每层的激活函数; list_de_act_funs: 数组,每层的激活函数返向函数; 
        lossFunc: 损失函数; deLossFunc: 损失函数的返向函数
        tfOneHot: 是否要对Y进行onehot处理; dimInFunc: 字典, 格式: {列:[函数]}, 把原始数据按函数增加多列"""
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        self.dimInFunc = dimInFunc
        self.list_num_hidden = list_num_hidden
        _ = self.bulid_net(dim_in=dim_in,list_num_hidden=list_num_hidden,list_act_funs=list_act_funs,
                           list_de_act_funs=list_de_act_funs)
        
    @staticmethod
    def sigmod(z):
        h = 1./(1+np.exp(-z))
        return h
    @staticmethod
    def de_sigmoid(z,h):
        return h*(1-h)
    @staticmethod
    def relu(z):
        h = np.maximum(z, 0)
        return h
    @staticmethod
    def de_relu(z,h):
        z[z <= 0] = 0
        z[z > 0] = 1.0
        return z
    @staticmethod
    def sincos(z):
        h = np.column_stack((np.sin(z),np.cos(z) ))
        return h
    @staticmethod
    def de_sincos(z,h):
        t = h.shape[-1]//2
        z = np.column_stack(( h[:,t:],-h[:,:t]))
        return z
    @staticmethod
    def mysin(z):
        h = np.column_stack((np.sin(z),np.cos(z) ))
        return h
    @staticmethod
    def de_mysin(z,h):
        t = h.shape[-1]//2
        z = h[:,t:]
        return z
    @staticmethod
    def mycos(z):
        h = np.column_stack((np.sin(z),np.cos(z) ))
        return h
    @staticmethod
    def de_mycos(z,h):
        t = h.shape[-1]//2
        z = -h[:,:t]
        return z
    @staticmethod
    def no_active(z):
        h = z
        return h
    @staticmethod
    def de_no_active(z,h):
        return np.ones(h.shape)
    @staticmethod
    def loss_L2(o,lab):
        diff = lab-o
        sqrDiff = diff ** 2
        return 0.5*np.sum(sqrDiff)
    @staticmethod
    def de_loss_L2(o,lab):
        return o-lab
    @staticmethod
    def loss_CE(o,lab):    
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        loss_ce = np.sum(-lab*np.log(p))
        return loss_ce
    @staticmethod
    def de_loss_CE(o,lab):
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        return p-lab
    @staticmethod
    def tfOneHot(x):
        """
        将一维类别数据转换为 one-hot 编码。
        参数: x : list / tuple / 1-D numpy.ndarray / pandas.Series
        返回: np.ndarray, shape=(len(x), n_categories), dtype=int
        """
        # 1. 统一转成一维 values
        if isinstance(x, pd.Series):
            values = x.tolist()
        elif isinstance(x, np.ndarray):
            if x.ndim != 1:
                raise ValueError("x 必须是一维数组")
            values = x.tolist()
        else:
            values = list(x)
        uniValues = np.unique(values)
        # 2. 检查空值
        # for i, v in enumerate(values):
        i = np.where(np.isnan(uniValues))
        if len(np.array(i).ravel()) >= 1:
            raise ValueError(f"转onehot的数据中存在空值")

        # 3. 输入的数据长度为0
        if len(values) == 0: return np.asarray([])

        # 4. 判断是否全部为数值型
        all_numeric = isinstance(uniValues, (np.integer, np.floating))
        # all_numeric = all(_is_numeric(v) for v in values)

        # 5. 得到排序后的唯一类别
        # uniValues = set(values)

        if all_numeric:
            # 数值型：按数值升序
            categories = sorted(uniValues)
        else:
            # 非数值型：按字典序；若混合类型不可比较，用 str 兜底
            try:
                categories = sorted(uniValues)
            except TypeError:
                categories = sorted(uniValues, key=lambda v: str(v))

        # 6. 建立类别到列索引的映射
        category_to_index = {c: i for i, c in enumerate(categories)}

        # 7. 生成 one-hot 矩阵
        out = np.zeros((len(values), len(categories)), dtype=int)
        for row, v in enumerate(values):
            out[row, category_to_index[v]] = 1
        return out
    def inputProcess(self,x):
        """对输入数据进行函数化处理, x: 原始的输入数据; delOri: 表示是否删除原数据(不能删除元数据)"""
        for i,v in self.dimInFunc.items():
            t = x[:,i]
            # if delOri == True:
            #     mask = np.ones(x.shape[1], dtype=bool)
            #     mask[i] = False
            for j in v:
                x = np.column_stack((x,j(t)))
        return x
    def test_category_acc(self,datas,labs_true):
        """测试模型精度: 正确数/总数"""
        output = self.fead_forward(datas)
        lab_det = np.argmax(output,axis=1)
        labs_true = np.argmax(labs_true,axis=1) 
        N_error = np.where(np.abs(labs_true-lab_det)>0)[0].shape[0]
    
        error_rate = N_error/np.shape(datas)[0]
        return error_rate
    def bulid_net(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs):
        """构建整个网络到layers中
        dim_in: 输入数据的维度(列数); list_num_hidden: 数组,每一层的神经元个数;
        list_act_funs: 数组, 每一层的激活函数; list_de_act_funs: 数组，每一层激活函数的返向传播函数
        返回: 网络层数"""
        # 逐层的进行网络构建
        if self.dimInFunc is not None:
            for k,v in self.dimInFunc.items():
                dim_in = dim_in + len(v)
        for i in range(len(list_num_hidden)):
            layer = {}
            # 定义每一层的权重
            if i ==0:
                # layer["w"]= 0.2*np.random.randn(dim_in,list_num_hidden[i])-0.1 # 用sigmoid激活函数
                layer["w"]= 0.01*np.random.rand(dim_in,list_num_hidden[i])  # 用relu 激活函数
                layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
            else:
                # layer["w"]= 0.2*np.random.randn(list_num_hidden[i-1],list_num_hidden[i])-0.1 # 用sigmoid激活函数
                if self.layers[i-1]['act_fun'].__name__ == 'sincos':
                    layer["w"]= 0.01*np.random.rand(list_num_hidden[i-1]*2,list_num_hidden[i])
                    layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
                else:
                    layer["w"]= 0.01*np.random.rand(list_num_hidden[i-1],list_num_hidden[i])
                    layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
                
            layer["act_fun"]= list_act_funs[i]
            layer["de_act_fun"]= list_de_act_funs[i]
            self.layers[i] = layer
        return len(self.layers.keys())
    def fead_forward(self,datas,laynames=None):
        """前向传播, 返回最后结果和对应层的输入(是字典)
        datas:第一层的输入; laynames: 数组,需要返回输入的中间层的序号(all,表示返回所有层)"""
        if self.dimInFunc is not None:
            datas = self.inputProcess(datas)
        midValue = {} #中间层的所有输入。
        
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)
        for i,v in enumerate(arr):
            layer = self.layers[v]
            if i == 0:
                inputs = datas
                z = np.dot(inputs,layer["w"]) + layer["b"]
                h = layer['act_fun'](z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
            else:
                inputs = h
                if self.layers[v-1]['act_fun'].__name__ == 'mysin':
                    t = inputs.shape[1]//2
                    z = np.dot(inputs[:,:t],layer["w"])+ layer["b"]
                    h = layer['act_fun'](z)
                elif self.layers[v-1]['act_fun'].__name__ == 'mycos':
                    t = inputs.shape[1]//2
                    z = np.dot(inputs[:,t:],layer["w"])+ layer["b"]
                    h =layer['act_fun'](z)
                else:
                    z = np.dot(inputs,layer["w"])+ layer["b"]
                    h = layer['act_fun'](z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
        return h,midValue
    def back_boardcast(self,datas,labs,alpha=0.01):
        """返向传播, 计算损失, 梯度, 更新参数
        datas: 输入的x; labs: 输入的y; alpha: 更新步长系数
        返回: 上次前向传播的loss
        """
        N,D = np.shape(datas)
        # 进行前馈操作
        output,midIn = self.fead_forward(datas,laynames='all') #datas可能已经更改
        # 计算 loss
        loss = self.lossFunc(output,labs)
        #从后向前计算
        deltas0 = self.deLossFunc(output,labs)
        # 从后向前计算误差
        deltas =[]
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)[::-1]
        for i,v in enumerate(arr):
            if i ==0: #目前最后一层的actFunc只能是no_active
                h = output
                z = midIn[v]['actIn']  
                delta = deltas0*self.layers[v]["de_act_fun"](z,h)
            else:
                h = midIn[v+1]['netIn']
                z = midIn[v]['actIn']  
                    
                delta = np.dot(delta,self.layers[v+1]["w"].T)*self.layers[v]["de_act_fun"](z,h)
                if self.layers[v]['act_fun'].__name__ == 'sincos':
                    t = delta.shape[1]
                    delta = 0.5*delta[:,:t//2]+0.5*delta[:,t//2:]
                    
            deltas.insert(0,delta)
        
        # 利用误差 对每一层的权重进行修成
        arr = np.asarray(list(self.layers.keys()))
        for i,v in enumerate(arr):
            # 计算 dw 与 db
            if v >= 1:
                if self.layers[v-1]['act_fun'].__name__ == 'mysin':
                    t = midIn[v]['netIn'].shape[1]//2
                    dw = np.dot(midIn[v]['netIn'][:,:t].T,deltas[v])
                elif self.layers[v-1]['act_fun'].__name__ == 'mycos':
                    t = midIn[v]['netIn'].shape[1]//2
                    dw = np.dot(midIn[v]['netIn'][:,t:].T,deltas[v])
                else:
                    dw = np.dot(midIn[v]['netIn'].T,deltas[v])
            else:
                dw = np.dot(midIn[v]['netIn'].T,deltas[v])
            db = np.sum(deltas[v],axis=0,keepdims=True)
            # 梯度下降
            self.layers[v]["w"] = self.layers[v]["w"] - alpha*dw
            self.layers[v]["b"] = self.layers[v]["b"] - alpha*db
            
            t = np.vstack((self.layers[v]['w'],self.layers[v]['b']))
            t = np.column_stack((t,np.vstack((self.layers[v]['w'],self.layers[v]['b'])) ))
            np.savetxt(f"D:/layer{v}.csv", t, delimiter=',', fmt='%d', mode='a')
        return loss,output
    def train(self,data_train,labs_train,epoch=500,batchSize=10):
        N,dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MySinNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train

        # 进行训练
        # n_epoch = 200
        # batchsize =4
        N_batch = N//batchSize if N % batchSize == 0 else N//batchSize + 1
        for i in range(epoch):
            # 数据打乱
            rand_index  = np.random.permutation(N).tolist()
            # 每个batch 更新一下weight
            loss_sum =0
            for j in range(N_batch):
                index = rand_index[j*batchSize:(j+1)*batchSize]
                batch_datas = data_train[index]
                batch_labs = lab_train_onehot[index]
                loss,output = self.back_boardcast(batch_datas,batch_labs,alpha=0.01)
                loss_sum = loss_sum+loss
                
            if self.tfOneHot == True and i%100 == 0:
                output,_ = self.fead_forward(datas=data_train)
                y_hat = np.argmax(output,axis=1)
                y = np.argmax(labs_train,axis=1)
                print(f"epoch {i}: loss: {loss}, accuracy: {np.sum(y_hat==y)}")
            elif i%100 == 0 and self.tfOneHot == False:
                print(f"epoch {i}: loss: {loss}")
        return loss_sum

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
        """根据二次多项式 y = a*x^2 + b*x + c 的系数, 求极值以及对应的 x 
        返回值: 极值对应x的值; 最小值(a>0); 最大值(a<0)"""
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
        """功能: 根据y的长度和二次拟合的误差对数据进行拆分, 如果不能拆分，那么就补充系数和残差; 拆分的结果直接放在rst字典中
        参数nm: 是rst字段中的key;
        返回: 拆分的key数组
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
        """把整个x,y拆成N段x,y,且输出拟合二次项参数"""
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
        """绘制出self.rst 字典中各段的图像"""
        x = []
        y = []
        fig,axs = plt.subplots(1,1)
        for i in self.rst.keys():
            _ = axs.scatter(x=self.rst[i]['x'],y=np.column_stack((self.rst[i]['x']**2,self.rst[i]['x'],
                                                                  np.ones_like(self.rst[i]['x']) ))@self.rst[i]['w'] ,
                            label=self.rst[i]['nm'])
            _ = axs.scatter(x=self.rst[i]['x'],y=self.rst[i]['y'],label=f"{self.rst[i]['nm']}ori")
        plt.show()

    @staticmethod
    def to_uniform_y(x, y, num=None, method='pchip', return_x=False, verbose=False):
        """
        将非均匀采样的 (x, y) 重采样到等距网格，得到可直接用于平滑的 y。

        Parameters
        ----------
        x : array-like
            原始 x 坐标（不必有序，可有重复，可有 NaN）
        y : array-like
            原始 y 值（与 x 等长，可含 NaN）
        num : int, optional
            等距网格的点数。默认 = 去除无效点后的有效点数。
            想保留更多细节可设大一些（如 2~4 倍）。
        method : {'linear', 'pchip', 'cubic'}, default 'pchip'
            插值方法：
            - linear : np.interp，最稳，无过冲
            - pchip  : 保形三次插值，无过冲且曲线光滑（推荐）
            - cubic  : 标准三次样条，光滑但可能过冲
        return_x : bool, default False
            True 时同时返回等距网格 x_uniform，方便对照/绘图
        verbose : bool, default False
            打印均匀性指标（间距变异系数 CV）

        Returns
        -------
        y_uniform : ndarray
            等距网格上的 y（长度 = num），可直接作为 smooth_and_derivative 的 y_raw
        x_uniform : ndarray (仅 return_x=True)
            等距网格 x = linspace(x.min(), x.max(), num)
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if len(x) != len(y):
            raise ValueError(f"x 与 y 长度不一致: {len(x)} vs {len(y)}")
        if len(x) < 2:
            raise ValueError("至少需要 2 个有效点")

        # 1) 去 NaN / Inf
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if len(x) < 2:
            raise ValueError("去掉 NaN/Inf 后有效点不足 2 个")

        # 2) 按 x 升序排列
        order = np.argsort(x)
        x, y = x[order], y[order]

        # 3) 合并重复 x（取 y 均值）
        if np.any(np.diff(x) <= 0):
            ux, inv = np.unique(x, return_inverse=True)
            inv = inv.ravel()
            uy = np.zeros_like(ux)
            cnt = np.zeros_like(ux)
            np.add.at(uy, inv, y)
            np.add.at(cnt, inv, 1)
            y = uy / cnt
            x = ux
            if len(x) < 2:
                raise ValueError("合并重复 x 后有效点不足 2 个")

        # 4) 均匀性体检
        dx = np.diff(x)
        cv = float(dx.std() / dx.mean()) if dx.mean() > 0 else 0.0
        if verbose:
            print(f"[to_uniform_y] 原始点数={len(x)}, "
                f"间距 min={dx.min():.3g}, max={dx.max():.3g}, "
                f"CV={cv:.3f}")
            if cv < 0.05:
                print("  提示: CV<0.05，数据已接近均匀，直接使用亦可。")

        # 5) 生成等距网格
        if num is None:
            num = len(x)
        num = int(num)
        if num < 2:
            raise ValueError("num 必须 >= 2")

        x_uniform = np.linspace(x.min(), x.max(), num)

        # 6) 插值
        if method == 'linear':
            y_uniform = np.interp(x_uniform, x, y)
        elif method == 'pchip':
            y_uniform = PchipInterpolator(x, y, extrapolate=True)(x_uniform)
        elif method == 'cubic':
            y_uniform = CubicSpline(x, y, extrapolate=True)(x_uniform)
        else:
            raise ValueError(f"未知 method: {method}，"
                            f"可选 'linear' / 'pchip' / 'cubic'")

        if return_x:
            return y_uniform, x_uniform
        return y_uniform
    def smooth_and_derivative(self, ky="0",funcName='gaussian', window_length=7, polyorder=3, sigma=3):
        """
        对一维数据做平滑拟合，返回平滑曲线、误差带、任意点导数函数。
        Parameters
        ----------
        y_raw : array-like 原始 y 值（一维）,直接使用对象中的y
        funcName : {'savgol_filter', 'gaussian'}平滑方式
        window_length : int, default 7 SG 滤波窗口长度（会自动调整为奇数，并 clamp 到数据长度内）
        polyorder : int, default 3  多项式阶数
        sigma : float, default 3 高斯滤波的标准差（以索引为单位）
        -------
        return: <dict> with keys:
            'y_smooth'   : ndarray, 平滑后的曲线
            'y_lower'    : ndarray, 误差带下界 (y_smooth - 1σ)
            'y_upper'    : ndarray, 误差带上界 (y_smooth + 1σ)
            'y_std'      : ndarray, 误差带半宽（1σ 估计）
            'deriv_func' : callable, deriv_func(x_eval=None)
                        - x_eval=None  → 返回所有原始点的导数数组
                        - x_eval=标量  → 返回该点导数（float）
                        - x_eval=数组  → 返回对应导数（ndarray，线性插值）
            'x'          : ndarray, 索引轴（0..N-1）
            'funcName', 'window_length', 'polyorder', 'sigma' : 参数记录
        """
        # y_raw = np.asarray(y_raw, dtype=float).ravel()
        N = len(self.rst[ky]['y'])
        if N < 3:
            raise ValueError("y_raw 至少需要 3 个点")

        x = np.arange(N, dtype=float)

        # ---------- 平滑 + 导数 ----------
        if funcName == 'savgol_filter':
            wl = int(window_length)
            if wl % 2 == 0:
                wl += 1                                  # 必须是奇数
            wl = min(wl, N if N % 2 == 1 else N - 1)     # 不超过数据长度
            if wl <= polyorder:
                raise ValueError(
                    f"window_length 调整后为 {wl}，必须 > polyorder({polyorder})。"
                    f"请减小 polyorder 或增大 window_length。"
                )
            y_smooth = savgol_filter(self.rst[ky]['y'], wl, polyorder, mode='interp')
            y_deriv  = savgol_filter(self.rst[ky]['y'], wl, polyorder, deriv=1, mode='interp')

            # 误差带：窗口内残差的 std
            resid = self.rst[ky]['y'] - y_smooth
            half  = wl // 2
            y_std = np.empty(N)
            for i in range(N):
                lo, hi = max(0, i - half), min(N, i + half + 1)
                seg = resid[lo:hi]
                y_std[i] = seg.std(ddof=1) if len(seg) > 1 else 0.0

        elif funcName == 'gaussian':
            sigma_idx = float(sigma)
            if sigma_idx <= 0:
                raise ValueError("sigma 必须 > 0")

            y_smooth = gaussian_filter1d(self.rst[ky]['y'], sigma=sigma_idx, order=0, mode='nearest')
            y_deriv  = gaussian_filter1d(self.rst[ky]['y'], sigma=sigma_idx, order=1, mode='nearest')

            # 误差带：约 ±3σ 窗口内残差的滑动 std（用 uniform_filter 快速计算）
            resid = self.rst[ky]['y'] - y_smooth
            win = max(3, int(6 * sigma_idx) | 1)         # 奇数窗口
            win = min(win, N if N % 2 == 1 else N - 1)
            mean_r  = uniform_filter1d(resid, size=win, mode='nearest')
            mean_r2 = uniform_filter1d(resid * resid, size=win, mode='nearest')
            y_std = np.sqrt(np.maximum(mean_r2 - mean_r ** 2, 0.0))
        else:
            raise ValueError(f"funcName 必须是 'savgol_filter' 或 'gaussian'，收到: {funcName}")

        y_lower = y_smooth - y_std
        y_upper = y_smooth + y_std

        # ---------- 任意点导数 ----------
        def deriv_func(x_eval=None):
            if x_eval is None:
                return y_deriv.copy()
            x_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))
            out = np.interp(x_arr, x, y_deriv,
                            left=y_deriv[0], right=y_deriv[-1])   # 边界用端点值外推
            # 标量输入 → 返回标量
            if np.isscalar(x_eval) or (isinstance(x_eval, np.ndarray) and x_eval.ndim == 0):
                return float(out[0])
            return out

        return {
            'y_smooth':   y_smooth,
            'y_lower':    y_lower,
            'y_upper':    y_upper,
            'y_std':      y_std,
            'deriv_func': deriv_func,
            'x':          x,
            'funcName':   funcName,
            'window_length': window_length if funcName == 'savgol_filter' else None,
            'polyorder':  polyorder if funcName == 'savgol_filter' else None,
            'sigma':      sigma if funcName == 'gaussian' else None,
        }
    def plot_smooth_result(self, result,ky="0", x=None, title=None, figsize=(10, 7)):
        """
        可视化 smooth_and_derivative 的结果（上：平滑+误差带；下：导数）。
        Parameters
        ----------
        y_raw : array-like; 对应self.rst[ky]['y']原始数据
        result : dict; smooth_and_derivative 函数的返回值
        x : array-like, optional
            用于显示的 x 轴（默认用索引）。
            注意：deriv_func 的输入仍以索引为单位，导数含义是 dy/d(index)。
        title : str, optional 总标题
        figsize : tuple 图像尺寸
        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        y_raw = np.asarray(self.rst[ky]['y'], dtype=float).ravel()
        N = len(y_raw)
        if x is None:
            x = np.arange(N, dtype=float)
        else:
            x = np.asarray(x, dtype=float)
            if len(x) != N:
                raise ValueError("x 的长度必须和 y_raw 一致")

        y_smooth = result['y_smooth']
        y_lower  = result['y_lower']
        y_upper  = result['y_upper']
        y_deriv  = result['deriv_func']()

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=figsize, sharex=True,
            gridspec_kw={'height_ratios': [2, 1]}
        )

        # ---- 上图：原始 + 平滑 + 误差带 ----
        ax1.scatter(x, y_raw, s=12, color='gray', alpha=0.5, label='raw', zorder=1)
        ax1.plot(x, y_smooth, 'C0', lw=2, label='smooth', zorder=3)
        ax1.fill_between(x, y_lower, y_upper,
                        color='C0', alpha=0.3, label='±1σ band', zorder=2)
        ax1.set_ylabel('y')
        ax1.legend(loc='best')
        ax1.grid(alpha=0.3)

        info = result['funcName']
        if info == 'savgol_filter':
            info += f" (window={result['window_length']}, order={result['polyorder']})"
        elif info == 'gaussian':
            info += f" (sigma={result['sigma']})"
        ax1.set_title(f'Smoothing: {info}')

        # ---- 下图：导数 ----
        ax2.plot(x, y_deriv, 'C1', lw=2, label='dy/d(index)')
        ax2.axhline(0, color='k', lw=0.5, ls='--')
        ax2.set_xlabel('index (or x)')
        ax2.set_ylabel('derivative')
        ax2.legend(loc='best')
        ax2.grid(alpha=0.3)

        if title:
            fig.suptitle(title)

        plt.tight_layout()
        return fig
    def find_smooth_extrema(self,y_smooth, x=None, kind='both', refine=True, include_endpoints=False):
        """
        求平滑曲线 y(x) 的局部极值点。
        Parameters
        ----------
        y_smooth : array-like 或 dict
            平滑后的 y 值数组；也可以直接传入 smooth_and_derivative 的返回值 dict，
            此时会自动取出 y_smooth 和 x（索引轴）。
        x : array-like, optional
            与 y_smooth 等长的 x 坐标。
            - 若 y_smooth 是 dict 且 x=None → 用 dict['x']（索引 0..N-1）
            - 若 y_smooth 是数组且 x=None → 用 0..N-1
            - 传入物理 x 时，结果即为物理坐标下的极值位置
        kind : {'both', 'max', 'min'}, default 'both'
            返回哪类极值：极大、极小、或两者
        refine : bool, default True
            是否用三点抛物线做亚网格精化（结果更精确，推荐）
        include_endpoints : bool, default False
            是否把首尾点也视为候选极值（一般不推荐，边界值不可靠）

        Returns
        -------
        extrema_y : ndarray
            极值（y 值），按 x 升序
        extrema_x : ndarray
            极值对应的 x 值，按 x 升序

        Notes
        -----
        返回顺序为 (极值_y, 极值_x)，与调用者描述一致。
        若需同时知道每个极值是 max 还是 min，可设 kind='both' 后用
        extremum_types 辅助判断（见下方示例），或分别调用 kind='max'/'min'。
        """
        # ---------- 1) 提取 y 和 x ----------
        if isinstance(y_smooth, dict):
            result = y_smooth
            y = np.asarray(result['y_smooth'], dtype=float).ravel()
            if x is None:
                x = result['x']
        else:
            y = np.asarray(y_smooth, dtype=float).ravel()
            if x is None:
                x = np.arange(len(y), dtype=float)

        x = np.asarray(x, dtype=float).ravel()
        if len(x) != len(y):
            raise ValueError(f"x 与 y 长度不一致: {len(x)} vs {len(y)}")
        N = len(y)
        if N < 3:
            return np.array([]), np.array([])

        # ---------- 2) 找局部极值（相邻比较） ----------
        idx_max, idx_min = [], []
        i_start = 0 if include_endpoints else 1
        i_end   = N if include_endpoints else N - 1

        for i in range(i_start, i_end):
            # 处理端点（include_endpoints=True 时）
            yl = y[i - 1] if i - 1 >= 0 else -np.inf
            yr = y[i + 1] if i + 1 < N else -np.inf
            if include_endpoints:
                # 端点只与单侧比较
                if i == 0:
                    if y[0] > y[1]: idx_max.append(0)
                    elif y[0] < y[1]: idx_min.append(0)
                    continue
                if i == N - 1:
                    if y[-1] > y[-2]: idx_max.append(N - 1)
                    elif y[-1] < y[-2]: idx_min.append(N - 1)
                    continue

            if y[i] > yl and y[i] > yr:
                idx_max.append(i)
            elif y[i] < yl and y[i] < yr:
                idx_min.append(i)

        # ---------- 3) 按 kind 筛选 ----------
        if kind == 'max':
            idx = sorted(idx_max)
        elif kind == 'min':
            idx = sorted(idx_min)
        elif kind == 'both':
            idx = sorted(idx_max + idx_min)
        else:
            raise ValueError(f"kind 必须是 'both'/'max'/'min'，收到: {kind}")

        if len(idx) == 0:
            return np.array([]), np.array([])

        idx = np.array(idx, dtype=int)

        # ---------- 4) 亚网格精化（三点抛物线拟合） ----------
        if refine:
            x_ext = np.empty(len(idx))
            y_ext = np.empty(len(idx))
            for j, i in enumerate(idx):
                if i == 0 or i == N - 1:
                    # 端点无法做三点拟合，直接用原值
                    x_ext[j], y_ext[j] = x[i], y[i]
                    continue
                x0, x1, x2 = x[i - 1], x[i], x[i + 1]
                y0, y1, y2 = y[i - 1], y[i], y[i + 1]
                # 三点抛物线 y = a x^2 + b x + c 的顶点
                # a = [ (y2-y1)/(x2-x1) - (y1-y0)/(x1-x0) ] / (x2-x0)
                denom = (x2 - x0)
                if abs(denom) < 1e-15:
                    x_ext[j], y_ext[j] = x1, y1
                    continue
                d1 = (y1 - y0) / (x1 - x0) if (x1 - x0) != 0 else 0.0
                d2 = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0.0
                a = (d2 - d1) / denom
                if abs(a) < 1e-15:
                    x_ext[j], y_ext[j] = x1, y1
                    continue
                b = d1 - a * (x1 + x0)
                x_peak = -b / (2 * a)
                # 保证精化点落在窗口内，否则回退
                if not (x0 <= x_peak <= x2):
                    x_ext[j], y_ext[j] = x1, y1
                    continue
                c = y0 - a * x0 ** 2 - b * x0
                y_peak = a * x_peak ** 2 + b * x_peak + c
                x_ext[j], y_ext[j] = x_peak, y_peak
        else:
            x_ext, y_ext = x[idx], y[idx]

        return y_ext, x_ext

if __name__ == "__main__":
    # rng = np.random.default_rng(0)
    # x = np.linspace(0, np.pi / 2, 60)
    # y = np.sin(x) + rng.normal(0, 0.002, x.size)
    # lsc = LinearSimCurve(x,y)

    # # 日常使用：只要 y_hat 和 mse
    # out = lsc.segmented_linear_regression(x, y, angle_diff_deg=10, mse_threshold=1e-5)
    # print("mse:", out["mse"])
    # # plt.plot(x, out["y_hat"])

    # # 调试：看切段和迭代
    # out = lsc.segmented_linear_regression(x, y, angle_diff_deg=10,
    #                                 mse_threshold=1e-5, debug=True)
    # print("converged:", out["converged"],
    #     "阈值:", out["angle_diff_threshold_deg"],
    #     "轮数:", out["n_iterations"],
    #     "段数:", len(out["segments"]))
    # for f in out["segments"]:
    #     print(f"  [{f['start']:>2},{f['end']:>2}] 点数={f['n_points']:>2} "
    #         f"角度={f['angle_deg']:.2f}°")
    pass