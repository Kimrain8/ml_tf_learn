import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter,savgol_coeffs
from IPython import embed

np.random.seed(0)
N = 200
x = np.linspace(0, 10, N)
y_raw = np.sin(x) + np.random.rand(N) * 2      # 带噪数据

#Savitzky–Golay 滤波  # ---- 平滑 ----
window = 21        # 必须是奇数，越大越平滑
poly   = 3         # 多项式阶数
y_smooth = savgol_filter(y_raw, window_length=window, polyorder=poly)
# dy = savgol_filter(y_raw, window_length=window, polyorder=poly, deriv=1, delta=x[1]-x[0])
conv_w = savgol_coeffs(window_length=window, polyorder=poly)
# ---- 误差带：用滑动窗口标准差 ----
# 注意：对 y_raw 做滑动 std 才是"数据本身的波动"
half = window // 2
y_std = np.array([
    y_raw[max(0, i-half): i+half+1].std(ddof=1)
    for i in range(N)
])

#2,高斯滤波
from scipy.ndimage import gaussian_filter1d
sigma = 2                          # 越大越平滑
y_smooth = gaussian_filter1d(y_raw, sigma=sigma)
# 误差带：同样可以基于平滑后的残差估计
resid = y_raw - y_smooth
y_std = gaussian_filter1d(np.abs(resid), sigma=sigma) * 1.25   # 粗略近似

# #3,滑动平均
# def moving_average(a, w):
#     k = np.ones(w) / w
#     return np.convolve(a, k, mode='same')   # 注意边缘会失真
# w = 15
# y_smooth = moving_average(y_raw, w)


# # 4,样条 / 多项式拟合（想得到解析式时用）
# from scipy.interpolate import UnivariateSpline
# spl = UnivariateSpline(x, y_raw, s=len(x)*0.5)   # s 越大越平滑
# y_smooth = spl(x)


plt.figure(figsize=(9, 4))
plt.scatter(x, y_raw, s=10, color='gray', alpha=0.5, label='raw')
plt.plot(x, y_smooth, 'C0', lw=2, label='smooth')
plt.fill_between(x, y_smooth - y_std, y_smooth + y_std,
                 color='C0', alpha=0.3, label='±1σ')
plt.xlabel('x'); plt.ylabel('y')
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
embed()
