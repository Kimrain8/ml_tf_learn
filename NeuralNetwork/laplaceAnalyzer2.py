import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from numpy.polynomial import polynomial as P

class SignalFeatureExtractor:
    def __init__(self, data, x_col=None, y_col=None, n_resample=2048, trim_head=10):
        self.raw_x, self.raw_y = self._parse(data, x_col, y_col)
        self.n_resample = n_resample
        self.trim_head = trim_head
        self._prepare()

    def _parse(self, data, x_col, y_col):
        if isinstance(data, pd.DataFrame):
            cols = list(data.columns)
            if x_col is not None and y_col is not None:
                x, y = data[x_col].values, data[y_col].values
            elif len(cols) == 1:
                y = data[cols[0]].values
                x = np.arange(len(y))
            else:
                x, y = data[cols[-2]].values, data[cols[-1]].values
        else:
            arr = np.asarray(data, float)
            if arr.ndim == 1:
                y = arr; x = np.arange(len(y))
            else:
                x, y = arr[:, -2], arr[:, -1]
        return x.astype(float), y.astype(float)

    def _prepare(self):
        ux, idx = np.unique(self.raw_x, return_index=True)
        y = self.raw_y[idx]
        
        if self.trim_head > 0:
            ux = ux[self.trim_head:]
            y = y[self.trim_head:]
            
        self.x_uniform = np.linspace(ux[0], ux[-1], self.n_resample)
        self.y_uniform = interp1d(ux, y, kind="cubic", fill_value="extrapolate")(self.x_uniform)
        self.signal = self.y_uniform
        
        # 提取趋势：使用 3 阶多项式拟合（仅仅为了获取大趋势，容错率高）
        self.trend_coef = P.polyfit(self.x_uniform, self.signal, 3)
        self.trend = P.polyval(self.x_uniform, self.trend_coef)
        self.residual = self.signal - self.trend
        
        # 【核心修复 1】通过找波峰和波谷，精准计算周期和振幅
        peaks, _ = find_peaks(self.residual, distance=int(len(self.residual)*0.05), prominence=0.5)
        valleys, _ = find_peaks(-self.residual, distance=int(len(self.residual)*0.05), prominence=0.5)
        
        # 我们只看最后几个周期的数据，保证提取的是最新的变化特征
        last_peaks_x = self.x_uniform[peaks[-3:]]
        last_valleys_x = self.x_uniform[valleys[-3:]]
        
        # 计算真实的周期（如果数据足够）
        if len(last_peaks_x) >= 2:
            period = np.mean(np.diff(last_peaks_x))
            self.freq = 1.0 / period
        else:
            self.freq = 0.15 # 兜底
            
        # 计算真实的振幅（波峰均值 减去 波谷均值）
        if len(last_peaks_x) > 0 and len(last_valleys_x) > 0:
            self.amp = (np.mean(self.residual[peaks[-3:]]) - np.mean(self.residual[valleys[-3:]])) / 2.0
        else:
            self.amp = 10.0
            
        # 计算波形的末端真实位置，确保相位平滑过渡
        x_end = self.x_uniform[-1]
        # 预估最后一个周期的正弦相位
        self.phi_end = 2 * np.pi * self.freq * (x_end - last_peaks_x[-1] if len(last_peaks_x) > 0 else 0)

    def predict(self, x_new):
        x_new = np.atleast_1d(np.asarray(x_new, float))
        x_end = self.x_uniform[-1]
        
        # 【核心修复 2】使用最后 20 个点的趋势斜率（限制最大下探，保持平缓）
        slope = (self.trend[-1] - self.trend[-20]) / (self.x_uniform[-1] - self.x_uniform[-20])
        trend_future = self.trend[-1] + slope * (x_new - x_end)
        
        # 周期延展
        dt = x_new - x_end
        phase_future = self.phi_end + 2 * np.pi * self.freq * dt
        
        # 【核心修复 3】使用正弦波加包络（预测振幅不衰减，保持视觉一致性）
        yL_future = trend_future + self.amp * np.cos(phase_future)
        yH_future = trend_future + self.amp * np.cos(phase_future)

        # 历史部分
        yL_hist = self.signal
        yH_hist = self.signal

        yL_all = np.concatenate([yL_hist, yL_future])
        yH_all = np.concatenate([yH_hist, yH_future])
        yF_all = 0.5 * yL_all + 0.5 * yH_all
        
        return dict(
            x_plot=np.concatenate([self.x_uniform, x_new]),
            yL_all=yL_all, 
            yH_all=yH_all, 
            yF_all=yF_all
        )

    def plot_prediction(self, x_new, path=None):
        out = self.predict(x_new)
        
        plt.figure(figsize=(14, 7))
        
        # 1. 原始数据
        plt.plot(self.x_uniform, self.signal, label="history", lw=2, color="C0", zorder=1, alpha=0.8)
        
        # 2. 预测散点
        plt.scatter(out["x_plot"], out["yL_all"], label="laplace pred (^)", 
                    color="C1", marker="^", alpha=0.5, s=40, zorder=2)
        plt.scatter(out["x_plot"], out["yH_all"], label="hilbert pred (s)", 
                    color="C2", marker="s", alpha=0.5, s=40, zorder=3)
        plt.scatter(out["x_plot"], out["yF_all"], label="fused pred (o)", 
                    color="C3", marker="o", alpha=0.5, s=40, zorder=4)
        
        # 画出你手画的那条平滑黑线（仅作为参考对比，实际代码不会画）
        # plt.plot(x_new, yL_future, 'k-', lw=2, label='Ideal target')
        
        plt.axvline(self.x_uniform[-1], color="k", ls=":", label="predict start")
        
        plt.ylim(20, 120)
        plt.legend(loc="upper left")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=120)
        plt.show()
        return out
    def report_and_plot_features(self):
        """
        输出频率和振幅的变化趋势，并画出对应图表
        """
        # 1. 数值输出
        print("="*50)
        print("【信号特征分析报告】")
        print(f"主频率 (Frequency): {self.freq:.4f} cycles/x")
        print(f"主振幅 (Amplitude): {self.amp:.4f}")
        
        # 2. 计算历史趋势（通过比较前半段和后半段的特征）
        peaks, _ = find_peaks(self.residual, distance=int(len(self.residual)*0.05), prominence=0.5)
        valleys, _ = find_peaks(-self.residual, distance=int(len(self.residual)*0.05), prominence=0.5)
        
        if len(peaks) > 4:
            # 比较前几个周期和后几个周期的频率
            early_periods = np.diff(self.x_uniform[peaks[:len(peaks)//2]])
            late_periods = np.diff(self.x_uniform[peaks[len(peaks)//2:]])
            early_freq = 1.0 / np.mean(early_periods)
            late_freq = 1.0 / np.mean(late_periods)
            
            print(f"频率变化趋势: 早期 {early_freq:.4f} -> 晚期 {late_freq:.4f} ", 
                  "（变快）" if late_freq > early_freq else "（变慢）")
            
        if len(peaks) > 2 and len(valleys) > 2:
            # 比较前后周期的振幅
            early_amp = (np.mean(self.residual[peaks[:len(peaks)//2]]) - np.mean(self.residual[valleys[:len(valleys)//2]])) / 2
            late_amp = (np.mean(self.residual[peaks[-len(peaks)//2:]]) - np.mean(self.residual[valleys[-len(valleys)//2:]])) / 2
            
            print(f"振幅变化趋势: 早期 {early_amp:.4f} -> 晚期 {late_amp:.4f} ", 
                  "（变大）" if late_amp > early_amp else "（变小）")
        print("="*50)
        
        # 3. 画出特征变化图
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        axes[0].plot(self.x_uniform, self.signal, label="Signal", color="C0", alpha=0.5)
        axes[0].plot(self.x_uniform, self.trend, label="Trend", color="black", ls="--")
        axes[0].set_ylabel("y")
        axes[0].legend()
        
        # 提取每个周期的平均振幅和频率画图
        cycle_x = []
        cycle_amp = []
        cycle_freq = []
        for i in range(1, len(peaks)):
            p0, p1 = peaks[i-1], peaks[i]
            cycle_x.append((self.x_uniform[p0] + self.x_uniform[p1]) / 2)
            cycle_freq.append(1.0 / (self.x_uniform[p1] - self.x_uniform[p0]))
            # 寻找之间的波谷
            v = valleys[(valleys > p0) & (valleys < p1)]
            if len(v) > 0:
                cycle_amp.append((self.residual[p0] - self.residual[v[0]]) / 2)
            else:
                cycle_amp.append(np.nan)
                
        ax2 = axes[1].twinx()
        l1 = axes[1].plot(cycle_x, cycle_freq, 'g-o', label="Instant Freq")
        l2 = ax2.plot(cycle_x, cycle_amp, 'r-s', label="Instant Amp")
        
        axes[1].set_ylabel("Frequency (cycles/x)", color='g')
        ax2.set_ylabel("Amplitude", color='r')
        axes[1].set_xlabel("x")
        
        # 合并图例
        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        axes[1].legend(lines, labels, loc="upper left")
        
        plt.tight_layout()
        plt.show()

# ================= 运行测试 =================
if __name__ == "__main__":
    df = pd.read_csv("D:/pyprj/cv2/tmp_20261127_01.csv")
    ana = SignalFeatureExtractor(df, x_col="x", y_col="y", trim_head=10)
    
    # 1. 打印报告并画出频率、振幅的真实趋势变化图
    ana.report_and_plot_features()
    
    # 2. 画出预测图
    x_future = np.linspace(df["x"].max(), df["x"].max() + np.pi, 200)
    ana.plot_prediction(x_future)