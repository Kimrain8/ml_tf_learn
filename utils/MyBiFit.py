import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.interpolate import PchipInterpolator, CubicSpline

import matplotlib.pyplot as plt


class MyFit():
    """全部使用二次项进行拟合, 根据最大值或最小值进行分段, 每段都使用二次项拟合"""
    def __init__(self,y,x=None,nm="0",sn=None,rsd=1e-6):
        """初始化, 把需要处理的x,y 都放入到对象中"""
        if x is None:
            x = np.asarray(range(len(y)))
        else:
            x = MyFit._to_numpy(x)
        y = MyFit._to_numpy(y)
        if sn is None:
            sn = np.asarray(range(len(y)))
        self.rst = {f"{nm}":{"x":x,"y":y,"nm":nm,"sn":sn}}
        self.keySeq = [nm]
        self.rsd = rsd
    
    def rpop(self,nm=None):
        """把rst中的nm pop出去"""
        if nm is None and len(self.keySeq)>=1:
            dd = self.rst.pop(self.keySeq[0])
            del self.keySeq[0]
        elif nm is not None and nm in self.keySeq:
            dd = self.rst.pop(nm)
            self.keySeq.remove(nm)
        else:
            raise "key不存在, pop失败"
        return dd
    def rpush(self,int1: dict):
        """把int1 这个字典 push进rst中"""
        nm = int1.get('nm')
        if nm in self.keySeq:
            raise "key已经存在, push失败"
        self.rst[nm] = int1
        self.keySeq = sorted(list(self.rst.keys()))
        return nm
    def rrename(self,nm1,nm2):
        """把rst中的key从nm1 改成nm2"""
        if nm1 in self.keySeq:
            self.rst[nm1]['nm'] = nm2
            idx = self.keySeq.index(nm1)
            self.keySeq[idx] = nm2
            return nm1
        else:
            raise f"{nm1}不存在, 改名失败"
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
            # raise ValueError("a 不能为 0,否则不是二次函数")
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
    def _split_x(self,nm,MinCnt=10):
        """功能: 根据y的长度和二次拟合的误差对数据进行拆分, 如果不能拆分,那么就补充系数和残差; 拆分的结果直接放在rst字典中
        参数nm: 是rst字段中的key;
        返回: 拆分的key数组
        """
        w,r,*_ = np.linalg.lstsq(np.column_stack((self.rst[nm]['x']**2,self.rst[nm]['x'],np.ones_like(self.rst[nm]['x']))),
                                 self.rst[nm]['y'] )
        self.rst[nm]['w'] = w
        self.rst[nm]['r'] = r
        if r <= self.rsd or len(self.rst[nm]['y'])<MinCnt:
            return None

        x_ext_sn_ori,x_ext_sn,x_sn_ext,x_ext = MyFit._find_ext_x(y=self.rst[nm]['y'],x=self.rst[nm]['x'],sn=self.rst[nm]['sn'],w=w)
        if len(self.rst[nm]['y']) - x_ext_sn < MinCnt + 1 or x_ext_sn < MinCnt:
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
    def train(self,MinCnt=10):
        """把整个x,y拆成N段x,y,且输出拟合二次项参数, 返回rst字典中有多少个key"""
        arr = list(self.keySeq)
        if len(arr) <= 0:
            return 0
        while len(arr)>=1 :
            nm = arr[0]
            arr = arr[1:]
            arr2 = self._split_x(nm=nm ,MinCnt=MinCnt)
            if arr2 is not None:
                arr2.extend(arr)
                arr = arr2
        # 最后把分解出来的各段进行按原顺序进行排序
        self.keySeq = sorted(list(self.rst.keys()))
        return len(self.rst.keys())
    def getEntityArr(self,ky):
        """获取rst中完整的ky对应的数组"""
        if len(self.keySeq) == 0:
            arr = np.array([])
        elif len(self.keySeq) == 1:
            arr = self.rst[self.keySeq[0]][ky]
        else:
            arr = self.rst[self.keySeq[0]][ky]
            for i in self.keySeq[1:]:
                arr = np.concat((arr,self.rst[i][ky][1:]))
        return arr
    def plot_all(self,kys=None):
        """绘制出self.rst 字典中各段的图像"""
        x = []
        y = []
        if kys is None:
            kys = self.rst.keys()
        fig,axs = plt.subplots(1,1)
        for i in kys:
            _ = axs.scatter(x=self.rst[i]['x'],y=np.column_stack((self.rst[i]['x']**2,self.rst[i]['x'],
                                                                  np.ones_like(self.rst[i]['x']) ))@self.rst[i]['w'] ,
                            label=self.rst[i]['nm'])
            _ = axs.scatter(x=self.rst[i]['x'],y=self.rst[i]['y'],label=f"{self.rst[i]['nm']}ori")
        plt.show()
    
    @staticmethod
    def to_uniform_y(x, y, num=None, method='pchip', return_x=False, verbose=False):
        """
        将非均匀采样的 (x, y) 重采样到等距网格,得到可直接用于平滑的 y。
        Parameters:
        x : array-like
            原始 x 坐标(不必有序,可有重复,可有 NaN)
        y : array-like
            原始 y 值(与 x 等长,可含 NaN)
        num : int, optional
            等距网格的点数。默认 = 去除无效点后的有效点数。
            想保留更多细节可设大一些(如 2~4 倍)。
        method : {'linear', 'pchip', 'cubic'}, default 'pchip'
            插值方法：
            - linear : np.interp,最稳,无过冲
            - pchip  : 保形三次插值,无过冲且曲线光滑(推荐)
            - cubic  : 标准三次样条,光滑但可能过冲
        return_x : bool, default False
            True 时同时返回等距网格 x_uniform,方便对照/绘图
        verbose : bool, default False
            打印均匀性指标(间距变异系数 CV)

        Returns
        -------
        y_uniform : ndarray
            等距网格上的 y(长度 = num),可直接作为 smooth_and_derivative 的 y_raw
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

        # 3) 合并重复 x(取 y 均值)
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
                print("  提示: CV<0.05,数据已接近均匀,直接使用亦可。")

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
            raise ValueError(f"未知 method: {method},"
                            f"可选 'linear' / 'pchip' / 'cubic'")

        if return_x:
            return y_uniform, x_uniform
        return y_uniform
    def smooth_and_derivative(self, ky="0",funcName='gaussian', window_length=7, polyorder=3, sigma=3):
        """
        对一维数据做平滑拟合,返回平滑曲线、误差带、任意点导数函数。
        Parameters:
        y_raw : array-like 原始 y 值(一维),直接使用对象中的y
        funcName : {'savgol_filter', 'gaussian'}平滑方式
        window_length : int, default 7 SG 滤波窗口长度(会自动调整为奇数,并 clamp 到数据长度内)
        polyorder : int, default 3  多项式阶数
        sigma : float, default 3 高斯滤波的标准差(以索引为单位)
        return: <dict> with keys:
            'y_smooth'   : ndarray, 平滑后的曲线
            'y_lower'    : ndarray, 误差带下界 (y_smooth - 1σ)
            'y_upper'    : ndarray, 误差带上界 (y_smooth + 1σ)
            'y_std'      : ndarray, 误差带半宽(1σ 估计)
            'deriv_func' : callable, deriv_func(x_eval=None)
                        - x_eval=None  → 返回所有原始点的导数数组
                        - x_eval=标量  → 返回该点导数(float)
                        - x_eval=数组  → 返回对应导数(ndarray,线性插值)
            'x'          : ndarray, 索引轴(0..N-1)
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
                    f"window_length 调整后为 {wl},必须 > polyorder({polyorder})。"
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

            # 误差带：约 ±3σ 窗口内残差的滑动 std(用 uniform_filter 快速计算)
            resid = self.rst[ky]['y'] - y_smooth
            win = max(3, int(6 * sigma_idx) | 1)         # 奇数窗口
            win = min(win, N if N % 2 == 1 else N - 1)
            mean_r  = uniform_filter1d(resid, size=win, mode='nearest')
            mean_r2 = uniform_filter1d(resid * resid, size=win, mode='nearest')
            y_std = np.sqrt(np.maximum(mean_r2 - mean_r ** 2, 0.0))
        else:
            raise ValueError(f"funcName 必须是 'savgol_filter' 或 'gaussian',收到: {funcName}")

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
        可视化 smooth_and_derivative 的结果(上：平滑+误差带；下：导数)。
        Parameters:
        y_raw : array-like; 对应self.rst[ky]['y']原始数据
        result : dict; smooth_and_derivative 函数的返回值
        x : array-like, optional
            用于显示的 x 轴(默认用索引)。
            注意：deriv_func 的输入仍以索引为单位,导数含义是 dy/d(index)。
        title : str, optional 总标题
        figsize : tuple 图像尺寸
        Returns:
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
        Parameters:
        y_smooth : array-like 或 dict
            平滑后的 y 值数组；也可以直接传入 smooth_and_derivative 的返回值 dict,
            此时会自动取出 y_smooth 和 x(索引轴)。
        x : array-like, optional
            与 y_smooth 等长的 x 坐标。
            - 若 y_smooth 是 dict 且 x=None → 用 dict['x'](索引 0..N-1)
            - 若 y_smooth 是数组且 x=None → 用 0..N-1
            - 传入物理 x 时,结果即为物理坐标下的极值位置
        kind : {'both', 'max', 'min'}, default 'both'
            返回哪类极值：极大、极小、或两者
        refine : bool, default True
            是否用三点抛物线做亚网格精化(结果更精确,推荐)
        include_endpoints : bool, default False
            是否把首尾点也视为候选极值(一般不推荐,边界值不可靠)
        Returns:
        extrema_y : ndarray
            极值(y 值),按 x 升序
        extrema_x : ndarray
            极值对应的 x 值,按 x 升序
        Notes
        -----
        返回顺序为 (极值_y, 极值_x),与调用者描述一致。
        若需同时知道每个极值是 max 还是 min, 可设 kind='both' 后用
        extremum_types 辅助判断(见下方示例),或分别调用 kind='max'/'min'。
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

        # ---------- 2) 找局部极值(相邻比较) ----------
        idx_max, idx_min = [], []
        i_start = 0 if include_endpoints else 1
        i_end   = N if include_endpoints else N - 1

        for i in range(i_start, i_end):
            # 处理端点(include_endpoints=True 时)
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
            raise ValueError(f"kind 必须是 'both'/'max'/'min',收到: {kind}")

        if len(idx) == 0:
            return np.array([]), np.array([])

        idx = np.array(idx, dtype=int)

        # ---------- 4) 亚网格精化(三点抛物线拟合) ----------
        if refine:
            x_ext = np.empty(len(idx))
            y_ext = np.empty(len(idx))
            for j, i in enumerate(idx):
                if i == 0 or i == N - 1:
                    # 端点无法做三点拟合,直接用原值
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
                # 保证精化点落在窗口内,否则回退
                if not (x0 <= x_peak <= x2):
                    x_ext[j], y_ext[j] = x1, y1
                    continue
                c = y0 - a * x0 ** 2 - b * x0
                y_peak = a * x_peak ** 2 + b * x_peak + c
                x_ext[j], y_ext[j] = x_peak, y_peak
        else:
            x_ext, y_ext = x[idx], y[idx]

        return y_ext, x_ext

class MyFitRst():
    """是对经过MyFit训练过的结果进行再处理, 主要处理本来应该在同一段的,但是分为多段"""
    def __init__(self,mft,rsd=1e-6):
        """初始化, 把需要处理的x,y 都放入到对象中"""
        self.mft = mft
        self.rsd = rsd
    def train(self,MinCnt=10):
        old_arr = self.mft.keySeq.copy()
        i = 1;old_cnt = len(old_arr)
        old_int1 = self.mft.rpop(old_arr[0])
        while i <= old_cnt - 1:
            old_int2 = self.mft.rpop(old_arr[i])
            old_nm1 = old_int1['nm']
            old_nm2 = old_int2['nm']
            x = np.concat((old_int1['x'],old_int2['x'][1:]))
            y = np.concat((old_int1['y'],old_int2['y'][1:]))
            sn = np.concat((old_int1['sn'],old_int2['sn'][1:]))
            new_mft = MyFit(y=y,x=x,nm=old_nm1,sn=sn)
            newKyCnt = new_mft.train(MinCnt=MinCnt)
            if newKyCnt == 1:
                old_int1 = new_mft.rpop(new_mft.keySeq[0])  # 这个实际上是新的，为了能继续循环，所以直接使用old_int1
                old_int1['nm'] = old_nm1
                # self.mft.rst[old_nm1] = old_int1 # 只返回一个分段，就不用添加进结果集了
            elif newKyCnt == 2:
                t = new_mft.rpop(new_mft.keySeq[0])
                t['nm'] = old_nm1
                _ = self.mft.rpush(t)
                old_int1 = new_mft.rpop(new_mft.keySeq[0])
                old_int1['nm'] = old_nm2
            else:
                new_keyseq = new_mft.keySeq.copy()
                for j,v in enumerate(new_keyseq):
                    dd = new_mft.rpop(v)
                    # dd['nm'] = f"{old_nm1}{j}"
                    if j < newKyCnt-1 :
                        # self.mft.rst[f"{old_nm1}{j}"] = dd
                        _ = self.mft.rpush(dd)
                old_int1 = dd
            i = i+1
        self.mft.rpush(old_int1)
        # self.mft.rst[old_int1['nm']] = old_int1
        # self.mft.keySeq = sorted(list(self.mft.rst.keys()))
        return len(self.mft.rst.keys())



if __name__ == "__main__":
    from IPython import embed
    # df = pd.read_pickle("D:/pyprj/cv2/NeuralNetwork/sinAngle_20261127_02.pkl")
    # x_seq = pd.to_numeric(df['x'], errors='coerce').values
    # y_seq = pd.to_numeric(df['angles'], errors='coerce').values
    
    # x_seq = np.linspace(0,30,100)
    # y_seq = np.sin(x_seq)
    
    x_seq = np.linspace(-6,7,300)
    y_seq = 2*np.sin(x_seq) + (0.5*x_seq**2 - x_seq - 3)/8
    
    mft = MyFit(y=y_seq,x=x_seq)
    mft.train(MinCnt=5)
    mft.plot_all()
    mfr = MyFitRst(mft=mft)
    mfr.train(MinCnt=5)
    mft.plot_all()
    embed()
