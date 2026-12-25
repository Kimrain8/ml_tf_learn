import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import numpy as np
import pandas as pd
from scipy.linalg import expm
from sklearn.datasets import load_iris
import matplotlib
# print(matplotlib.matplotlib_fname())
# print(matplotlib.matplotlib_fname())
matplotlib.use('QtAgg')   # 或 'TkAgg'/'Qt5Agg' 需要安装PyQt5或PyQt6 / 'MacOSX'
import matplotlib.pyplot as plt
# print(plt.rcParams['font.sans-serif'])
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False   # 修复负号显示成方块
from IPython import embed
from utils.MyTools import MyTools as mt
# print(matplotlib.get_backend())

def _normalize(A):
    """
    将输入统一转为 Python 结构，并识别维度。
    返回:
        (is_2d, data)
        - is_2d=False: data 是一维 list
        - is_2d=True : data 是 N×2 的 list[list]
    """
    # ---------- torch.Tensor ----------
    try:
        import torch
        if isinstance(A, torch.Tensor):
            arr = A.detach().cpu()
            if arr.dim() == 2:
                if arr.shape[1] == 1:
                    return False, arr.ravel().tolist()
                if arr.shape[1] == 2:
                    return True, arr.tolist()
                raise ValueError("二维 Tensor 必须是 N×1 或 N×2")
            if arr.dim() != 1:
                raise ValueError("Tensor 必须是一维或二维")
            return False, arr.tolist()
    except ImportError:
        pass

    # ---------- numpy.ndarray ----------
    try:
        import numpy as np
        if isinstance(A, np.ndarray):
            if A.ndim == 2:
                if A.shape[1] == 1:
                    return False, A.ravel().tolist()
                if A.shape[1] == 2:
                    return True, A.tolist()
                raise ValueError("二维 ndarray 必须是 N×1 或 N×2")
            if A.ndim != 1:
                raise ValueError("ndarray 必须是一维或二维")
            return False, A.tolist()
    except ImportError:
        pass

    # ---------- pandas.DataFrame ----------
    try:
        import pandas as pd
        if isinstance(A, pd.DataFrame):
            if A.shape[1] == 1:
                return False, A.iloc[:, 0].tolist()
            if A.shape[1] == 2:
                return True, A.values.tolist()
            raise ValueError("DataFrame 必须是 1 列或 2 列")
    except ImportError:
        pass

    # ---------- range / list / tuple ----------
    if isinstance(A, range):
        return False, list(A)

    data = list(A)
    if data and isinstance(data[0], (list, tuple)):
        if all(isinstance(r, (list, tuple)) and len(r) == 1 for r in data):
            return False, [r[0] for r in data]
        if all(isinstance(r, (list, tuple)) and len(r) == 2 for r in data):
            return True, [list(r) for r in data]
        raise ValueError("二维 list 必须是 N×1 或 N×2")

    return False, data

def calc_avg(A, N):
    """
    计算移动平均数 / 移动加权归一化

    参数:
        A:
            - 一维: ndarray / Tensor / DataFrame / range / list / tuple
              计算方式: 每个窗口的算术平均值
            - 二维 (N×2): 每行 (v, w)，计算方式:
                sum(A[i-N+1:i+1, 0] * A[i-N+1:i+1, 1])
                -------------------------------------------
                  || A[i-N+1:i+1, 0] ||_2
              即分子为加权滑动和，分母为第 1 列窗口的 L2 模长。
        N: 窗口大小（正整数）

    返回:
        list: 长度与输入相同，前 N-1 个为 None

    示例:
        >>> calc_avg([1,2,3,4,5,6,7,8,9], 3)
        [None, None, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

        >>> calc_avg([[1,2],[3,4],[5,6],[7,8]], 2)
        [None, 4.427188724235731, 7.203..., 9.998...]
    """
    # ---------- 参数校验 ----------
    if not isinstance(N, int) or isinstance(N, bool) or N < 1:
        raise ValueError("N 必须是正整数")

    is_2d, data = _normalize(A)
    n = len(data)
    if n == 0:
        return []
    if N > n:
        return [None] * n

    result = [None] * (N - 1)

    if is_2d:
        # ===== 二维: num / sqrt(sq) =====
        # num = Σ v*w,  sq = Σ v²  (v=第1列, w=第2列)
        num = 0.0
        sq = 0.0
        for r in data[:N]:
            v, w = r[0], r[1]
            num += v * w
            sq += v * v
        result.append(_safe_div(num, sq))

        for i in range(N, n):
            ov, ow = data[i - N]
            nv, nw = data[i]
            num += nv * nw - ov * ow
            sq += nv * nv - ov * ov        # 平方和也能 O(1) 滑动
            result.append(_safe_div(num, sq))
    else:
        # ===== 一维: 移动平均 =====
        w = sum(data[:N])
        result.append(w / N)
        for i in range(N, n):
            w += data[i] - data[i - N]
            result.append(w / N)

    return result

def _safe_div(num, sq):
    """
    计算 num / sqrt(sq)，处理 sq <= 0 及浮点误差导致的微小负值。
    """
    if sq <= 0.0:
        # 模长为 0：分母无意义。约定返回 nan（比抛异常/返回 0 更易被识别）
        return float("nan")
    return num / math.sqrt(sq)


"""使用分段线性回归, 模拟曲线方程"""

class LinearSimCurve():
    """分段线性回归"""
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

def seriesAngles():
    """x不断增加长度后, 和y的角度"""
    x = np.linspace(-np.pi,10*np.pi,700)
    y = np.sin(x)

    angles = []
    angles2 = []
    x_angles = []
    y_angles = []
    start = 4
    for i in range(start,len(x)+1):
        x_angles.append(x[i-1])
        y_angles.append(y[i-1])
        angles.append(mt.myVectorAngle(x[:i],y[:i]))
        angles2.append(mt.myVectorAngle(np.ones_like(x)[:i],y[:i]))
    # embed()
    # y_rel = calc_avg(np.column_stack((x,y)),30 )
    # y_rel5 = calc_avg(np.column_stack((x,y)),60 )
    # y_rel6 = calc_avg(np.column_stack((x,y)),90 )
    # y_rel7 = calc_avg(np.column_stack((x,y)),120 )
    # y_rel8 = calc_avg(np.column_stack((x,y)),140 )
    # y_rel9 = calc_avg(np.column_stack((x,y)),150 )
    
    y_rel = calc_avg(y,20 )
    y_rel5 = calc_avg(y,40 )
    y_rel6 = calc_avg(y,60 )
    y_rel7 = calc_avg(y,80 )
    y_rel8 = calc_avg(y,140 )
    y_rel9 = calc_avg(y,150 )
    
    
    arr = np.column_stack((x_angles,y_angles,angles,angles2,y_rel[len(y_rel) - len(angles2):],
                           y_rel5[len(y_rel5) - len(angles2):],y_rel6[len(y_rel6) - len(angles2):],
                           y_rel7[len(y_rel7) - len(angles2):],y_rel8[len(y_rel8) - len(angles2):],
                           y_rel9[len(y_rel9) - len(angles2):]))
    

    df = pd.DataFrame(arr,columns=['x','y','angles','angle2','y_rel','y_rel5','y_rel6','y_rel7','y_rel8','y_rel9'])
    df.replace(np.nan,None,inplace=True)
    df['cnt'] = range(start,len(x)+1)
    
    
    # embed()
    df.to_pickle("sinAngle_20261127_01.pkl")

def seriesAngles2():
    """当向量不断延申，对应的角度变化：[[sin(x),1],[sin(x),1]] -> [[sin(x),1],[sin(x),1],[sin(x),1]]"""
    x = np.linspace(-np.pi,20*np.pi,700)
    x2 = np.ones_like(x)
    y = np.sin(x)

    angles = [0]
    angles2 = [0]
    rst = []
    

    for i in range(3,len(x)+1):
        
        arr = np.column_stack((x[:i],x2[:i],y[:i]))
        Q1,R1 = np.linalg.qr(arr)
        rst.append([mt.myVectorAngle(R1[:,0],R1[:,2]),mt.myVectorAngle(R1[:,1],R1[:,2]),mt.myVectorAngle(R1[:,0],R1[:,1])])
        

    

    df = pd.DataFrame(rst,columns=['angle1','angle2','angle3'])
    df['cnt'] = range(len(df))
    # embed()
    df.to_pickle("tmp_20261127_02.pkl")


def test_matspace():
    x = np.linspace(0,7,50,endpoint=True)
    y = np.sin(x)
    x = np.column_stack((x,np.ones_like(x) ))
    angle_xy = mt.myVectorAngle(x[:,0],y)
    angle_x_xproj = mt.myVectorAngle(mt.myVectorProject(x,B=y),y)
    print(f"x和y的角度: {angle_xy},y和y投影的角度: {angle_x_xproj}")
    print("原始线性回归",np.linalg.lstsq(x,y))
    y1 = mt.myVrotaion(x[:,0],y,np.pi*1/180) #只要向目标旋转一点点角度，那么就可以很好的的回归出结果
    Q0,R0 = np.linalg.qr(np.column_stack((x,y1)) ) #原始的qr分解
    w0,rsd0 ,*_ = np.linalg.lstsq(Q0,y)
    
    #现在新增加一个点: (0.3,1)
    y1 = mt.myVrotaion(x[:,0],np.sin(x[:,0]*2),np.pi*10/180)
    # y1 = np.sin(x[:,0]*(1/10.0))
    # embed()
    x = np.column_stack((x,y1))
    
    w,rsd,*_ = np.linalg.lstsq(x,y)
    print(w,rsd)
    fig,axs = plt.subplots(2,1)
    axs[0].scatter(x=x[:,0],y=x@w)
    axs[1].scatter(x=x[:,0],y=y1)
    plt.show()
    embed()

def test_matspace2():
    df = pd.read_pickle("D:/pyprj/cv2/NeuralNetwork/sinAngle_20261127_02.pkl")
    x_seq = pd.to_numeric(df['x'], errors='coerce').values
    y_seq = pd.to_numeric(df['angles'], errors='coerce').values
    
    
    
    embed()

# 测试一下这个场景，矩阵A @ 向量b，对向量b再补充一个向量，补充的向量是矩阵A的特征向量，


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
    # out = lsc.segmented_linear_regression(x, y, angle_diff_deg=10,mse_threshold=1e-5, debug=True)
    # print("converged:", out["converged"],
    #     "阈值:", out["angle_diff_threshold_deg"],
    #     "轮数:", out["n_iterations"],
    #     "段数:", len(out["segments"]))
    # for f in out["segments"]:
    #     print(f"  [{f['start']:>2},{f['end']:>2}] 点数={f['n_points']:>2} "
    #         f"角度={f['angle_deg']:.2f}°")
    # seriesAngles()
    # seriesAngles2()
    # test_matspace2()
    
    # 如果是一个椭圆，对于二次项拟合会是什么结果
    t = np.linspace(0,3*np.pi,200)
    x_seq = 4*np.sin(t)
    y_seq = 2*np.cos(t)
    # embed()
    
    pass
    


