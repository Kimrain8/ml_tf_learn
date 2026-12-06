import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, chirp

# 1. 生成一个测试信号：频率从 20Hz 线性增加到 100Hz 的啁啾信号，并施加幅度调制
duration = 1.0
fs = 400.0
samples = int(fs * duration)
t = np.arange(samples) / fs
signal = chirp(t, 20.0, t[-1], 100.0)
signal *= (1.0 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))  # 3Hz 的幅度调制

# 2. 计算解析信号
analytic_signal = hilbert(signal)

# 3. 提取幅度包络
# 解析信号的模（绝对值）即为信号的瞬时幅度包络
amplitude_envelope = np.abs(analytic_signal)

# 4. 提取瞬时频率
# 瞬时相位是解析信号的相位角，需要先解卷绕 (unwrap) 以消除 2π 跳变
instantaneous_phase = np.unwrap(np.angle(analytic_signal))
# 对瞬时相位求导即可得到瞬时频率 (乘以 fs / 2π 进行单位转换)
instantaneous_frequency = (np.diff(instantaneous_phase) / (2.0 * np.pi) * fs)

# 5. 可视化
fig, (ax0, ax1) = plt.subplots(nrows=2, figsize=(10, 6))
ax0.plot(t, signal, label='原始信号', alpha=0.7)
ax0.plot(t, amplitude_envelope, label='幅度包络', linewidth=2)
ax0.set_xlabel("时间 (s)")
ax0.legend(loc='upper left')
ax0.set_title("希尔伯特变换应用：包络提取与瞬时频率")

ax1.plot(t[1:], instantaneous_frequency, color='orange')
ax1.set_xlabel("时间 (s)")
ax1.set_ylabel("频率 (Hz)")
ax1.set_ylim(0.0, 120.0)
ax1.set_title("瞬时频率")
fig.tight_layout()
plt.show()