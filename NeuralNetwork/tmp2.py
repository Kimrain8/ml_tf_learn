import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib.pyplot as plt
from utils.MyTf import MyFit


# # ============================================================
# # 函数 1：平滑拟合 + 误差带 + 任意点导数
# # ============================================================
# def smooth_and_derivative(y_raw, funcName, window_length=7, polyorder=3, sigma=3):
#     """
#     对一维数据做平滑拟合，返回平滑曲线、误差带、任意点导数函数。

#     Parameters
#     ----------
#     y_raw : array-like
#         原始 y 值（一维）
#     funcName : {'savgol_filter', 'gaussian'}
#         平滑方式
#     window_length : int, default 7
#         SG 滤波窗口长度（会自动调整为奇数，并 clamp 到数据长度内）
#     polyorder : int, default 3
#         SG 多项式阶数
#     sigma : float, default 3
#         高斯滤波的标准差（以索引为单位）

#     Returns
#     -------
#     dict with keys:
#         'y_smooth'   : ndarray, 平滑后的曲线
#         'y_lower'    : ndarray, 误差带下界 (y_smooth - 1σ)
#         'y_upper'    : ndarray, 误差带上界 (y_smooth + 1σ)
#         'y_std'      : ndarray, 误差带半宽（1σ 估计）
#         'deriv_func' : callable, deriv_func(x_eval=None)
#                        - x_eval=None  → 返回所有原始点的导数数组
#                        - x_eval=标量  → 返回该点导数（float）
#                        - x_eval=数组  → 返回对应导数（ndarray，线性插值）
#         'x'          : ndarray, 索引轴（0..N-1）
#         'funcName', 'window_length', 'polyorder', 'sigma' : 参数记录
#     """
#     y_raw = np.asarray(y_raw, dtype=float).ravel()
#     N = len(y_raw)
#     if N < 3:
#         raise ValueError("y_raw 至少需要 3 个点")

#     x = np.arange(N, dtype=float)

#     # ---------- 平滑 + 导数 ----------
#     if funcName == 'savgol_filter':
#         wl = int(window_length)
#         if wl % 2 == 0:
#             wl += 1                                  # 必须是奇数
#         wl = min(wl, N if N % 2 == 1 else N - 1)     # 不超过数据长度
#         if wl <= polyorder:
#             raise ValueError(
#                 f"window_length 调整后为 {wl}，必须 > polyorder({polyorder})。"
#                 f"请减小 polyorder 或增大 window_length。"
#             )
#         y_smooth = savgol_filter(y_raw, wl, polyorder, mode='interp')
#         y_deriv  = savgol_filter(y_raw, wl, polyorder, deriv=1, mode='interp')

#         # 误差带：窗口内残差的 std
#         resid = y_raw - y_smooth
#         half  = wl // 2
#         y_std = np.empty(N)
#         for i in range(N):
#             lo, hi = max(0, i - half), min(N, i + half + 1)
#             seg = resid[lo:hi]
#             y_std[i] = seg.std(ddof=1) if len(seg) > 1 else 0.0

#     elif funcName == 'gaussian':
#         sigma_idx = float(sigma)
#         if sigma_idx <= 0:
#             raise ValueError("sigma 必须 > 0")

#         y_smooth = gaussian_filter1d(y_raw, sigma=sigma_idx, order=0, mode='nearest')
#         y_deriv  = gaussian_filter1d(y_raw, sigma=sigma_idx, order=1, mode='nearest')

#         # 误差带：约 ±3σ 窗口内残差的滑动 std（用 uniform_filter 快速计算）
#         resid = y_raw - y_smooth
#         win = max(3, int(6 * sigma_idx) | 1)         # 奇数窗口
#         win = min(win, N if N % 2 == 1 else N - 1)
#         mean_r  = uniform_filter1d(resid, size=win, mode='nearest')
#         mean_r2 = uniform_filter1d(resid * resid, size=win, mode='nearest')
#         y_std = np.sqrt(np.maximum(mean_r2 - mean_r ** 2, 0.0))
#     else:
#         raise ValueError(f"funcName 必须是 'savgol_filter' 或 'gaussian'，收到: {funcName}")

#     y_lower = y_smooth - y_std
#     y_upper = y_smooth + y_std

#     # ---------- 任意点导数 ----------
#     def deriv_func(x_eval=None):
#         if x_eval is None:
#             return y_deriv.copy()
#         x_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))
#         out = np.interp(x_arr, x, y_deriv,
#                         left=y_deriv[0], right=y_deriv[-1])   # 边界用端点值外推
#         # 标量输入 → 返回标量
#         if np.isscalar(x_eval) or (isinstance(x_eval, np.ndarray) and x_eval.ndim == 0):
#             return float(out[0])
#         return out

#     return {
#         'y_smooth':   y_smooth,
#         'y_lower':    y_lower,
#         'y_upper':    y_upper,
#         'y_std':      y_std,
#         'deriv_func': deriv_func,
#         'x':          x,
#         'funcName':   funcName,
#         'window_length': window_length if funcName == 'savgol_filter' else None,
#         'polyorder':  polyorder if funcName == 'savgol_filter' else None,
#         'sigma':      sigma if funcName == 'gaussian' else None,
#     }


# # ============================================================
# # 函数 2：可视化
# # ============================================================
# def plot_smooth_result(y_raw, result, x=None, title=None, figsize=(10, 7)):
#     """
#     可视化 smooth_and_derivative 的结果（上：平滑+误差带；下：导数）。

#     Parameters
#     ----------
#     y_raw : array-like
#         原始数据
#     result : dict
#         smooth_and_derivative 的返回值
#     x : array-like, optional
#         用于显示的 x 轴（默认用索引）。
#         注意：deriv_func 的输入仍以索引为单位，导数含义是 dy/d(index)。
#     title : str, optional
#         总标题
#     figsize : tuple
#         图像尺寸

#     Returns
#     -------
#     fig : matplotlib.figure.Figure
#     """
#     y_raw = np.asarray(y_raw, dtype=float).ravel()
#     N = len(y_raw)
#     if x is None:
#         x = np.arange(N, dtype=float)
#     else:
#         x = np.asarray(x, dtype=float)
#         if len(x) != N:
#             raise ValueError("x 的长度必须和 y_raw 一致")

#     y_smooth = result['y_smooth']
#     y_lower  = result['y_lower']
#     y_upper  = result['y_upper']
#     y_deriv  = result['deriv_func']()

#     fig, (ax1, ax2) = plt.subplots(
#         2, 1, figsize=figsize, sharex=True,
#         gridspec_kw={'height_ratios': [2, 1]}
#     )

#     # ---- 上图：原始 + 平滑 + 误差带 ----
#     ax1.scatter(x, y_raw, s=12, color='gray', alpha=0.5, label='raw', zorder=1)
#     ax1.plot(x, y_smooth, 'C0', lw=2, label='smooth', zorder=3)
#     ax1.fill_between(x, y_lower, y_upper,
#                      color='C0', alpha=0.3, label='±1σ band', zorder=2)
#     ax1.set_ylabel('y')
#     ax1.legend(loc='best')
#     ax1.grid(alpha=0.3)

#     info = result['funcName']
#     if info == 'savgol_filter':
#         info += f" (window={result['window_length']}, order={result['polyorder']})"
#     elif info == 'gaussian':
#         info += f" (sigma={result['sigma']})"
#     ax1.set_title(f'Smoothing: {info}')

#     # ---- 下图：导数 ----
#     ax2.plot(x, y_deriv, 'C1', lw=2, label='dy/d(index)')
#     ax2.axhline(0, color='k', lw=0.5, ls='--')
#     ax2.set_xlabel('index (or x)')
#     ax2.set_ylabel('derivative')
#     ax2.legend(loc='best')
#     ax2.grid(alpha=0.3)

#     if title:
#         fig.suptitle(title)

#     plt.tight_layout()
#     return fig


# ============================================================
# 使用示例
# ============================================================
if __name__ == '__main__':
    np.random.seed(0)
    N = 200
    x = np.linspace(0, 10, N)
    y = np.sin(x) + np.random.rand(N) * 2

    mfit = MyFit(y,x=x)
    
    # ---- 方式 1：Savitzky-Golay ----
    r1 = mfit.smooth_and_derivative(funcName= 'savgol_filter',
                               window_length=21, polyorder=3)
    fig1 = mfit.plot_smooth_result(r1, x=x, title='Savitzky-Golay')
    plt.show()

    # ---- 方式 2：高斯 ----
    r2 = mfit.smooth_and_derivative(funcName='gaussian', sigma=4)
    fig2 = mfit.plot_smooth_result(r2, title='Gaussian')
    aa = mfit.find_smooth_extrema(r2)
    fig2.axes[0].scatter(aa[1],aa[0])
    plt.show()

    # ---- 测试任意点导数 ----
    print("索引 50 的导数   :", r1['deriv_func'](50))
    print("索引 50-55 的导数:", r1['deriv_func']([50, 51, 52, 53, 54, 55]))
    print("全部点导数形状   :", r1['deriv_func']().shape)
    print("索引 50 的平滑值 :", r1['y_smooth'][50],
          "±", r1['y_std'][50])