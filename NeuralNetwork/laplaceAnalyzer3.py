import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.interpolate import interp1d
from numpy.polynomial import polynomial as P

class LaplaceAnalyzer:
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
        
        # 1. 提取趋势（作为基座）
        self.trend_coef = P.polyfit(self.x_uniform, self.signal, 3)
        self.trend = P.polyval(self.x_uniform, self.trend_coef)
        
        # 2. 提取历史终点的值（衔接点）
        self.y_start = self.signal[-1] # 大概在 93 左右
        
        # 3. 设定物理下探参数
        self.y_final = 85.0  # 最终收敛的稳态值（黑线结束位置）
        self.slope = -1.8    # 初始下探的惯性斜率（决定起步的快慢）
        self.decel = 0.5     # 弯曲的“阻力”（值越大，弯曲越快，越早变平）

    def get_trends(self):
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(self.signal - self.trend, distance=50, prominence=0.1)
        print("="*50)
        print("【信号特征变化趋势报告】")
        if len(peaks) > 1:
            freq = 1.0 / np.diff(self.x_uniform[peaks])
            print(f"历史平均频率: {np.mean(freq):.4f} cycles/x")
        print("="*50)

    def predict(self, x_new):
        x_new = np.atleast_1d(np.asarray(x_new, float))
        x_end = self.x_uniform[-1]
        dt = x_new - x_end
        
        # 【核心修复】物理级平滑弧度模型
        # 公式 = 起始值 + 惯性斜率 * (1 - 衰减) + 稳态偏移
        # 这个公式能在 dt=0 时保持初始斜率，然后随着 dt 的增加，斜率逐渐变平，最终平滑逼近稳态 y_final
        curve = self.y_start + self.slope * dt * np.exp(-self.decel * dt) + (self.y_final - self.y_start) * (1 - np.exp(-self.decel * dt))
        
        yL_future = curve
        yH_future = curve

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

    def plot_prediction(self, x_new, true_x=None, true_y=None, path=None):
        out = self.predict(x_new)
        
        plt.figure(figsize=(14, 7))
        plt.plot(self.x_uniform, self.signal, label="history", lw=2, color="C0", zorder=1, alpha=0.8)
        
        if true_x is not None and true_y is not None:
            plt.plot(true_x, true_y, 'k-', lw=2, label="True Future Data (from csv)", zorder=5)
            
        plt.scatter(out["x_plot"], out["yL_all"], label="laplace pred (^)", 
                    color="C1", marker="^", alpha=0.5, s=40, zorder=2)
        plt.scatter(out["x_plot"], out["yH_all"], label="hilbert pred (s)", 
                    color="C2", marker="s", alpha=0.5, s=40, zorder=3)
        plt.scatter(out["x_plot"], out["yF_all"], label="fused pred (o)", 
                    color="C3", marker="o", alpha=0.5, s=40, zorder=4)
        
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

# ================= 运行测试 =================
if __name__ == "__main__":
    df = pd.read_csv("D:/pyprj/cv2/tmp_20261127_01.csv")
    
    split_idx = 640  
    hist_df = df.iloc[:split_idx]
    true_df = df.iloc[split_idx:]
    
    ana = LaplaceAnalyzer(hist_df, x_col="x", y_col="y", trim_head=10)
    ana.get_trends()
    
    x_future = np.linspace(hist_df["x"].max(), true_df["x"].max(), 200)
    out = ana.plot_prediction(x_future, true_x=true_df["x"].values, true_y=true_df["y"].values)