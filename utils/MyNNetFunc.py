# nn_functions.py
"""激活函数、损失函数及其反向传播函数。
所有函数都通过 @register 注册到全局表 _REGISTRY,
便于 MyNNet.save_structure / load_model 按名字序列化与反序列化。

自定义扩展方式:
    import nn_functions as F
    @F.register('swish')
    def swish(z): return z / (1 + np.exp(-z))
    @F.register('de_swish')
    def de_swish(z, h): ...          # z 是激活前输入, h 是激活后输出
之后即可 MyNNet(..., list_act_funs=[F.swish, ...]) 并正常存取。
"""
import numpy as np
_GELU_C = float(np.sqrt(2.0 / np.pi))
_REGISTRY = {}

def register(name):
    """把一个函数注册到全局表, 使其可以被序列化/反序列化。"""
    def deco(f):
        if name in _REGISTRY and _REGISTRY[name] is not f:
            raise KeyError(f"注册名冲突: {name!r}")
        _REGISTRY[name] = f
        return f
    return deco

def get(name):
    """根据名字取回函数对象; 未注册时抛 KeyError。"""
    if name not in _REGISTRY:
        raise KeyError(
            f"未注册的函数: {name!r}; 请先用 @nn_functions.register 注册")
    return _REGISTRY[name]

def all_names():
    return list(_REGISTRY.keys())

def name_of(func):
    """反向查找: 根据函数对象找注册名, 用于结构序列化。"""
    for n, f in _REGISTRY.items():
        if f is func:
            return n
    raise ValueError(
        f"函数 {getattr(func, '__name__', func)} 未注册; "
        f"请先用 @nn_functions.register 注册")


# ============ 激活 & 反向 ============
@register('sigmod')
def sigmod(z):
    return 1. / (1 + np.exp(-z))
@register('de_sigmoid')
def de_sigmoid(z, h):
    return h * (1 - h)
@register('relu')
def relu(z):
    return np.maximum(z, 0)
@register('de_relu')
def de_relu(z, h):
    z = z.copy()          # 拷贝, 避免污染 midIn 中的 actIn
    z[z <= 0] = 0
    z[z > 0] = 1.0
    return z
@register('no_active')
def no_active(z):
    return z
@register('de_no_active')
def de_no_active(z, h):
    return np.ones(h.shape)
@register('tanh')
def tanh(z): return np.tanh(z)
@register('de_tanh')
def de_tanh(z, h): return 1 - h ** 2

"""============自定义的激活和反激活函数============"""
@register('sincos')
def sincos(z):
    h = np.column_stack((np.sin(z),np.cos(z) ))
    return h
@register('de_sincos')
def de_sincos(z,h):
    t = h.shape[-1]//2
    z = np.column_stack(( h[:,t:],-h[:,:t]))
    return z
@register('mysin')
def mysin(z):
    h = np.sin(z)+z
    return h
@register('de_mysin')
def de_mysin(z,h):
    z = np.cos(z) + 1
    return z
@register('mycos')
def mycos(z):
    h = np.cos(z)+z
    return h
@register('de_mycos')
def de_mycos(z,h):
    z = 1 - np.sin(z)
    return z
@register('mysqu')
def mysqu(z):
    h = np.square(z)
    return h
@register('de_mysqu')
def de_mysqu(z,h):
    return 2*z

"""============ 现代激活: SiLU ============
f(x) = x · σ(x)
f'(x) = σ(x) · (1 + x·(1-σ(x)))"""
@register('silu')
def silu(z):
    z = np.asarray(z, dtype=float)
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    return z * s
@register('de_silu')
def de_silu(z, h):
    z = np.asarray(z, dtype=float)
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    return s * (1.0 + z * (1.0 - s))
"""============ 现代激活: GELU (tanh 近似, GPT-2 同款) ============
# u = sqrt(2/pi) · (x + 0.044715·x³)
# f(x) = 0.5·x·(1 + tanh(u))
# f'(x) = 0.5·(1 + tanh(u)) + 0.5·x·(1-tanh²(u))·du/dx"""

@register('gelu')
def gelu(z):
    z = np.asarray(z, dtype=float)
    u = _GELU_C * (z + 0.044715 * z ** 3)
    return 0.5 * z * (1.0 + np.tanh(u))
@register('de_gelu')
def de_gelu(z, h):
    z = np.asarray(z, dtype=float)
    u = _GELU_C * (z + 0.044715 * z ** 3)
    t = np.tanh(u)
    du_dz = _GELU_C * (1.0 + 3.0 * 0.044715 * z ** 2)
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * du_dz

# ============ 损失 & 反向 ============
@register('loss_L2')
def loss_L2(o, lab):
    diff = lab - o
    return 0.5 * np.mean(diff ** 2)
@register('de_loss_L2')
def de_loss_L2(o, lab):
    return o - lab
def _log_softmax(o):
    o = np.asarray(o, dtype=float)
    o = o - np.max(o, axis=1, keepdims=True)
    return o - np.log(np.sum(np.exp(o), axis=1, keepdims=True))
def _softmax(o):
    o = np.asarray(o, dtype=float)
    o = o - np.max(o, axis=1, keepdims=True)
    e = np.exp(o)
    return e / np.sum(e, axis=1, keepdims=True)
@register('loss_CE')
def loss_CE(o, lab):
    # 由 -np.sum(...) 改成 -np.mean(...)
    return -np.mean(np.sum(lab * _log_softmax(o), axis=1))
@register('de_loss_CE')
def de_loss_CE(o, lab):
    return _softmax(o) - lab

