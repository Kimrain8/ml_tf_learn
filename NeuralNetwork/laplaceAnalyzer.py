import numpy as np
import pandas as pd
from scipy.signal import hilbert, stft
from scipy.interpolate import interp1d
from numpy.polynomial import polynomial as P

class LaplaceAnalyzer:
    """
    对 1 列或 2 列时序数据做：
      1) 严格拉普拉斯变换（复平面扫描，找极点 -> 全局复频率）
      2) Hilbert 瞬时振幅/瞬时频率（逐点序列）
      3) STFT 时频谱（交叉验证）
      4) 分段汇总趋势（每 N 点的均值/斜率）
      5) 整体结论（频率/振幅的变化方向）
    支持非等间隔采样（内部插值到等间隔）。
    """

    def __init__(self, data, x_col=None, y_col=None,
                 n_resample=2048, detrend=False, poly_deg=3,
                 seg_len=64):
        """
        data: DataFrame 或 ndarray (n,) / (n,2)
        x_col,y_col: DataFrame 时的列名/索引；None 时自动判断
        n_resample: 插值到等间隔后的点数
        detrend: 是否在时频分析前去掉多项式趋势（默认 False，保留趋势）
        poly_deg: 去趋势多项式阶数 / 趋势拟合阶数
        seg_len: 分段汇总的每段点数
        """
        self.raw_x, self.raw_y = self._parse(data, x_col, y_col)
        self.n_resample = n_resample
        self.detrend = detrend
        self.poly_deg = poly_deg
        self.seg_len = seg_len
        self._prepare()

    # ---------- 输入适配 ----------
    def _parse(self, data, x_col, y_col):
        if isinstance(data, pd.DataFrame):
            cols = list(data.columns)
            if x_col is not None and y_col is not None:
                x = data[x_col].to_numpy(float)
                y = data[y_col].to_numpy(float)
            elif len(cols) == 1:
                y = data[cols[0]].to_numpy(float)
                x = np.arange(len(y), dtype=float)
            elif len(cols) >= 2:
                # 默认：倒数第二列为 x，最后一列为 y（附件1 即 x,y）
                x = data[cols[-2]].to_numpy(float)
                y = data[cols[-1]].to_numpy(float)
            else:
                raise ValueError("DataFrame 至少需要 1 列")
        else:
            arr = np.asarray(data, float)
            if arr.ndim == 1:
                y = arr; x = np.arange(len(y), dtype=float)
            elif arr.shape[1] == 1:
                y = arr[:, 0]; x = np.arange(len(y), dtype=float)
            elif arr.shape[1] >= 2:
                x = arr[:, -2]; y = arr[:, -1]
            else:
                raise ValueError("数组形状不支持")
        return x, y

    # ---------- 预处理：排序 + 插值到等间隔 ----------
    def _prepare(self):
        order = np.argsort(self.raw_x)
        x, y = self.raw_x[order], self.raw_y[order]
        # 去重 x
        ux, idx = np.unique(x, return_index=True)
        y = y[idx]
        if len(ux) < 4:
            raise ValueError("有效点太少")
        self.x_uniform = np.linspace(ux[0], ux[-1], self.n_resample)
        self.y_uniform = interp1d(ux, y, kind="linear",
                                  bounds_error=False, fill_value="extrapolate")(self.x_uniform)
        self.dx = self.x_uniform[1] - self.x_uniform[0]
        self.fs = 1.0 / self.dx  # 采样率

        # 趋势项（多项式拟合基线）
        self.trend_coef = P.polyfit(self.x_uniform, self.y_uniform, self.poly_deg)
        self.trend = P.polyval(self.x_uniform, self.trend_coef)
        self.residual = self.y_uniform - self.trend

        self.signal = self.residual if self.detrend else self.y_uniform

    # ---------- 1) 严格拉普拉斯变换（复平面扫描） ----------
    def laplace_transform(self, sigma_range=(-20, 2, 60), omega_range=None):
        """
        计算 F(s) = ∫ f(t) e^{-s t} dt，s = sigma + j*omega
        返回 sigma, omega 网格与 |F(s)|，并给出峰值（主导极点）
        """
        t = self.x_uniform - self.x_uniform[0]
        f = self.signal
        sig = np.linspace(*sigma_range)
        if omega_range is None:
            fmax = self.fs / 2
            omega_range = (-2*np.pi*fmax, 2*np.pi*fmax, 200)
        om = np.linspace(*omega_range)
        S, W = np.meshgrid(sig, om)
        # F = sum f_i * e^{-(sigma+jw)t_i} * dt
        expo = np.exp(-(S[..., None] + 1j*W[..., None]) * t[None, None, :])
        F = np.sum(f[None, None, :] * expo, axis=-1) * self.dx
        mag = np.abs(F)
        # 峰值（排除 sigma 过大导致的数值爆炸区域，取 |F| 最大点）
        iw, isig = np.unravel_index(np.argmax(mag), mag.shape)
        peak = dict(sigma=float(S[iw, isig]),
                    omega=float(W[iw, isig]),
                    freq_hz=float(W[iw, isig] / (2*np.pi)),
                    decay_rate=float(-S[iw, isig]),
                    magnitude=float(mag[iw, isig]))
        return dict(sigma=sig, omega=om, magnitude=mag,
                    peak=peak, x=t)

    # ---------- 2) Hilbert 瞬时振幅/频率 ----------
    def hilbert_features(self):
        z = hilbert(self.signal)
        amp = np.abs(z)
        phase = np.unwrap(np.angle(z))
        inst_freq = np.gradient(phase, self.x_uniform) / (2*np.pi)
        return dict(t=self.x_uniform, amplitude=amp,
                    inst_freq_hz=inst_freq, analytic=z)

    # ---------- 3) STFT ----------
    def stft_features(self, nperseg=128):
        f, tt, Z = stft(self.signal, fs=self.fs, nperseg=nperseg,
                        noverlap=nperseg//2, boundary=None)
        return dict(freqs=f, times=tt + self.x_uniform[0],
                    mag=np.abs(Z))

    # ---------- 4) 分段汇总趋势 ----------
    def segment_trend(self, arr, name):
        n = len(arr)
        segs = []
        for s in range(0, n, self.seg_len):
            e = min(s + self.seg_len, n)
            if e - s < 3: break
            xs = self.x_uniform[s:e]; ys = arr[s:e]
            slope = np.polyfit(xs, ys, 1)[0]
            segs.append(dict(start=float(xs[0]), end=float(xs[-1]),
                             mean=float(np.mean(ys)),
                             slope=float(slope),
                             name=name))
        return segs

    # ---------- 5) 整体结论 ----------
    def overall_conclusion(self, inst_freq, amp):
        f_slope = np.polyfit(self.x_uniform, inst_freq, 1)[0]
        a_slope = np.polyfit(self.x_uniform, amp, 1)[0]
        def word(s):
            return "上升" if s > 0 else ("下降" if s < 0 else "平稳")
        return dict(
            freq_mean=float(np.mean(inst_freq)),
            freq_std=float(np.std(inst_freq)),
            freq_trend=word(f_slope), freq_slope=float(f_slope),
            amp_mean=float(np.mean(amp)),
            amp_std=float(np.std(amp)),
            amp_trend=word(a_slope), amp_slope=float(a_slope),
        )

    # ---------- 一站式分析 ----------
    def analyze(self, laplace_kwargs=None):
        laplace_kwargs = laplace_kwargs or {}
        lap = self.laplace_transform(**laplace_kwargs)
        hf = self.hilbert_features()
        sf = self.stft_features()
        seg_freq = self.segment_trend(hf["inst_freq_hz"], "inst_freq")
        seg_amp  = self.segment_trend(hf["amplitude"], "amplitude")
        concl = self.overall_conclusion(hf["inst_freq_hz"], hf["amplitude"])
        result = dict(
            x=self.x_uniform, y=self.signal,
            trend=dict(coef=self.trend_coef, curve=self.trend,
                       slope=float(np.polyfit(self.x_uniform, self.trend, 1)[0])),
            laplace=lap, hilbert=hf, stft=sf,
            segment_freq=seg_freq, segment_amp=seg_amp,
            conclusion=concl,
        )
        self.result = result
        return result

    # ---------- 导出 ----------
    def to_dataframe(self):
        hf = self.result["hilbert"]
        return pd.DataFrame({
            "x": hf["t"],
            "signal": self.signal,
            "trend": self.trend,
            "amplitude": hf["amplitude"],
            "inst_freq_hz": hf["inst_freq_hz"],
        })

    def to_csv(self, path):
        self.to_dataframe().to_csv(path, index=False)
        print(f"[saved] {path}")

    def report(self):
        r = self.result
        p = r["laplace"]["peak"]
        c = r["conclusion"]
        print("="*60)
        print("拉普拉斯域主极点：")
        print(f"  s* = {p['sigma']:.4f} + j{p['omega']:.4f}")
        print(f"  -> 频率 {p['freq_hz']:.4f} Hz, 衰减率 {p['decay_rate']:.4f}")
        print("-"*60)
        print("Hilbert 瞬时特征：")
        print(f"  频率 均值 {c['freq_mean']:.4f} Hz, 标准差 {c['freq_std']:.4f}, 趋势 {c['freq_trend']}")
        print(f"  振幅 均值 {c['amp_mean']:.4f}, 标准差 {c['amp_std']:.4f}, 趋势 {c['amp_trend']}")
        print("-"*60)
        print("分段汇总（频率）：")
        for s in r["segment_freq"]:
            print(f"  [{s['start']:.2f},{s['end']:.2f}] mean={s['mean']:.4f} slope={s['slope']:.4f}")
        print("分段汇总（振幅）：")
        for s in r["segment_amp"]:
            print(f"  [{s['start']:.2f},{s['end']:.2f}] mean={s['mean']:.4f} slope={s['slope']:.4f}")
        print("="*60)

    # ---------- 画图 ----------
    def plot(self, path=None):
        import matplotlib.pyplot as plt
        r = self.result
        hf = r["hilbert"]
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

        ax = axes[0]
        ax.plot(self.x_uniform, self.signal, label="signal")
        ax.plot(self.x_uniform, self.trend, "--", label="trend")
        ax.legend(); ax.set_ylabel("y")

        ax = axes[1]
        ax.plot(hf["t"], hf["amplitude"], color="C1")
        ax.set_ylabel("amplitude (envelope)")

        ax = axes[2]
        ax.plot(hf["t"], hf["inst_freq_hz"], color="C2")
        ax.set_ylabel("instantaneous freq (Hz)")
        ax.set_xlabel("x")
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=120)
            print(f"[saved] {path}")
        plt.show()

        # STFT 单独一张
        sf = r["stft"]
        plt.figure(figsize=(10, 4))
        plt.pcolormesh(sf["times"], sf["freqs"], sf["mag"], shading="auto")
        plt.ylabel("freq (Hz)"); plt.xlabel("x"); plt.title("STFT")
        plt.colorbar(label="|STFT|")
        plt.tight_layout()
        if path:
            sp = str(path).replace(".png", "_stft.png")
            plt.savefig(sp, dpi=120)
            print(f"[saved] {sp}")
        plt.show()

    # ==================== 预测相关 ====================
    def _fit_poly_trend(self, y, deg=2):
        coef = np.polyfit(self.x_uniform, y, deg)
        return lambda xx: np.polyval(coef, xx), coef

    # ---------- 方法 A：拉普拉斯域复指数模型预测 ----------
    def fit_laplace_model(self, n_poles=3, sigma_range=(-20, 2, 60), omega_range=None):
        """
        拉普拉斯模型：趋势(多项式) + 拉普拉斯极点(复指数)
        """
        # 1. 拟合趋势（使用 2 阶多项式，适合你这种先升后平的走势）
        trend_coef = np.polyfit(self.x_uniform, self.signal, 2)
        trend_fit = np.poly1d(trend_coef)
        residual = self.signal - trend_fit(self.x_uniform)
        
        # 2. 在残差上计算拉普拉斯扫描
        lap = self.laplace_transform(sigma_range=sigma_range, omega_range=omega_range)
        mag = lap["magnitude"]
        S, W = np.meshgrid(lap["sigma"], lap["omega"])
        
        flat = np.argsort(mag.ravel())[::-1]
        peaks = []
        for idx in flat:
            iw, isig = np.unravel_index(idx, mag.shape)
            s_, w_ = S[iw, isig], W[iw, isig]
            
            # 【修复】只跳过极低频（避免提取趋势本身），保留高频
            if abs(w_) < 2.0:  
                continue
            # 限制正极点防止爆炸
            s_ = min(s_, 0.0) 
            
            # 去重（距离太近的极点合并）
            if all(abs(s_-p[0]) + abs(w_-p[1]) > 0.5 for p in peaks):
                peaks.append((s_, w_))
            if len(peaks) >= n_poles:
                break

        t = self.x_uniform - self.x_uniform[0]
        
        # 3. 用提取的极点拟合残差
        cols = []
        for s_, w_ in peaks:
            e = np.exp(s_ * t)
            cols.append(e * np.cos(w_ * t))
            cols.append(e * np.sin(w_ * t))
        
        if cols:
            H = np.column_stack(cols)
            coef, *_ = np.linalg.lstsq(H, residual, rcond=None)
        else:
            coef = np.array([])

        def predict(x_new):
            tn = np.asarray(x_new, float)
            # 趋势项预测
            y_pred = trend_fit(tn)
            # 振荡项预测
            if len(peaks) > 0:
                t_shift = tn - self.x_uniform[0]
                C = []
                for s_, w_ in peaks:
                    e = np.exp(s_ * t_shift)
                    C.append(e * np.cos(w_ * t_shift))
                    C.append(e * np.sin(w_ * t_shift))
                y_pred += np.column_stack(C) @ coef
            return y_pred

        self.laplace_model = dict(peaks=peaks, coef=coef, predict=predict)
        return self.laplace_model

    # ---------- 方法 B：Hilbert 瞬时特征外推预测 ----------
    def fit_hilbert_model(self):
        """
        Hilbert 模型：趋势(多项式) + 基于末尾状态的等周期外推
        """
        # 1. 拟合趋势
        trend_coef = np.polyfit(self.x_uniform, self.signal, 2)
        trend_fit = np.poly1d(trend_coef)
        residual = self.signal - trend_fit(self.x_uniform)
        
        # 2. 对残差做 Hilbert
        z = hilbert(residual)
        amp = np.abs(z)
        phase = np.unwrap(np.angle(z))
        inst_freq = np.gradient(phase, self.x_uniform) / (2*np.pi)
        
        # 3. 取最后 20% 的数据作为稳定估计值
        tail_n = max(10, len(amp) // 5)
        A_stable = np.mean(amp[-tail_n:])
        f_stable = np.mean(inst_freq[-tail_n:])
        
        phi_end = phase[-1]
        x_end = self.x_uniform[-1]

        def predict(x_new):
            tn = np.asarray(x_new, float)
            y_pred = trend_fit(tn)
            
            # 振荡外推：从最后一个历史点的相位开始，按稳定频率推进
            phi_new = phi_end + 2 * np.pi * f_stable * (tn - x_end)
            y_pred += A_stable * np.cos(phi_new)
            return y_pred

        self.hilbert_model = dict(A=A_stable, f=f_stable, 
                                  phi_end=phi_end, x_end=x_end, predict=predict)
        return self.hilbert_model

    # ---------- 融合预测 ----------
    def predict(self, x_new, method="fuse", n_poles=3):
        x_new = np.atleast_1d(np.asarray(x_new, float))
        if not hasattr(self, "laplace_model"):
            self.fit_laplace_model(n_poles=n_poles)
        if not hasattr(self, "hilbert_model"):
            self.fit_hilbert_model()

        yL = self.laplace_model["predict"](x_new)
        yH = self.hilbert_model["predict"](x_new)

        # 历史拟合误差计算（重点修复：必须用原始 self.signal 比较）
        xh = self.x_uniform
        yL_h = self.laplace_model["predict"](xh)
        yH_h = self.hilbert_model["predict"](xh)
        
        eL = np.mean((yL_h - self.signal)**2) + 1e-12
        eH = np.mean((yH_h - self.signal)**2) + 1e-12
        
        wL, wH = (1/eL), (1/eH)
        wL, wH = wL/(wL+wH), wH/(wL+wH)
        yF = wL * yL + wH * yH

        out = dict(x_new=x_new, laplace=yL, hilbert=yH,
                   fused=yF, weights=dict(laplace=wL, hilbert=wH),
                   fit_mse=dict(laplace=float(eL), hilbert=float(eH)))
        self.prediction = out
        return out

    def plot_prediction(self, x_new, method="fuse", path=None, **kw):
        import matplotlib.pyplot as plt
        
        # 强制重新计算模型，防止复用旧的错误模型
        self.fit_laplace_model(n_poles=kw.get("n_poles", 3))
        self.fit_hilbert_model()
        out = self.predict(x_new, method=method)
        
        plt.figure(figsize=(11, 5))
        plt.plot(self.x_uniform, self.signal, label="history", lw=2, color="C0")
        
        # 为了展示历史拟合效果，把 x_new 拼接到历史 x 后面
        x_plot = np.concatenate([self.x_uniform, x_new])
        
        yL_all = np.concatenate([self.laplace_model["predict"](self.x_uniform), out["laplace"]])
        yH_all = np.concatenate([self.hilbert_model["predict"](self.x_uniform), out["hilbert"]])
        
        # 重新计算融合
        yF_all = out["weights"]["laplace"] * yL_all + out["weights"]["hilbert"] * yH_all
        
        plt.plot(x_plot, yL_all, "--", label="laplace pred", color="C1")
        plt.plot(x_plot, yH_all, "--", label="hilbert pred", color="C2")
        plt.plot(x_plot, yF_all, "-", lw=2, label="fused pred", color="C3")
        
        plt.axvline(self.x_uniform[-1], color="k", ls=":", label="predict start")
        plt.legend(); plt.xlabel("x"); plt.ylabel("y")
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=120); print(f"[saved] {path}")
        plt.show()
        return out

if __name__ == "__main__":
    df = pd.read_csv("D:/pyprj/cv2/tmp_20261127_01.csv")
    # ana = LaplaceAnalyzer(df, x_col="x", y_col="y",n_resample=2048, detrend=False, seg_len=64)
    # res = ana.analyze()
    # ana.report()
    # ana.to_csv("analysis.csv")
    # ana.plot("plot.png")
    
    ana = LaplaceAnalyzer(df, x_col="x", y_col="y", detrend=False)
    ana.analyze()

    # 历史区间 x∈[-π,π]，向外推一个周期量级
    x_future = np.linspace(df["x"].min(), df["x"].max() + np.pi, 300)
    # out = ana.predict(x_future, method="fuse", n_poles=3, deg=1)
    # 改成：
    # out = ana.predict(x_future, method="fuse", n_poles=3)
    # print("权重:", out["weights"])
    # print("历史拟合 MSE:", out["fit_mse"])
    # ana.plot_prediction(x_future, method="fuse", path="pred.png")
    
    # x_future = np.linspace(df["x"].max(), df["x"].max() + np.pi, 300)
    out = ana.plot_prediction(x_future, method="fuse", n_poles=3)
    print("融合权重 (Laplace, Hilbert):", out["weights"])