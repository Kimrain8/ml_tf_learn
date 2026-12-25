# my_nnet.py
import os
import ast
import json
import pickle
import numpy as np

from MyNNLayer import LayerNorm, SelfAttention
import MyNNetFunc as F
from MyNNetData import tfOneHot as _tfOneHot
"""带注意力机制的神经网络"""

def _sinusoidal_pe(T, D):
    """正弦位置编码, 返回 (T, D)。公式与 Attention Is All You Need 一致。"""
    pos = np.arange(T, dtype=float).reshape(T, 1)
    i   = np.arange(D, dtype=float).reshape(1, D)
    angle = pos / np.power(10000.0, (2.0 * (i // 2)) / D)
    pe = np.zeros((T, D), dtype=float)
    pe[:, 0::2] = np.sin(angle[:, 0::2])   # 偶数维 -> sin
    pe[:, 1::2] = np.cos(angle[:, 1::2])   # 奇数维 -> cos
    return pe

_PARAM_FMTS = ('npz', 'pkl', 'py', 'json')

class MyNNet():
    """自定义神经网络: dense(全连接) + 自注意力 + mean-pool, 支持残差、结构/参数分离存取。"""

    # 兼容别名
    sigmod       = staticmethod(F.sigmod)
    de_sigmoid   = staticmethod(F.de_sigmoid)
    relu         = staticmethod(F.relu)
    de_relu      = staticmethod(F.de_relu)
    no_active    = staticmethod(F.no_active)
    de_no_active = staticmethod(F.de_no_active)
    loss_L2      = staticmethod(F.loss_L2)
    de_loss_L2   = staticmethod(F.de_loss_L2)
    loss_CE      = staticmethod(F.loss_CE)
    de_loss_CE   = staticmethod(F.de_loss_CE)
    tfOneHot     = staticmethod(_tfOneHot)

    def __init__(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs,
                 lossFunc, deLossFunc, tfOneHot=False, list_residual=None,
                 list_layer_types=None, attn_num_heads=1,pos_encoding='none', max_len=None,
                 ffn_dim=None):
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        self.dim_in = int(dim_in)
        self.list_num_hidden = list(list_num_hidden)
        self.list_act_funs = list(list_act_funs)
        self.list_de_act_funs = list(list_de_act_funs)

        if list_residual is None:
            list_residual = [False] * len(list_num_hidden)
        if list_layer_types is None:
            list_layer_types = ['dense'] * len(list_num_hidden)
        assert len(list_residual) == len(list_num_hidden)
        assert len(list_layer_types) == len(list_num_hidden)

        self.list_residual = list(list_residual)
        self.list_layer_types = list(list_layer_types)
        self.attn_num_heads = int(attn_num_heads)
        self.pos_encoding = pos_encoding
        self.max_len = int(max_len) if max_len is not None else None
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else None   # None -> 4*D
        if pos_encoding == 'learned':
            if self.max_len is None:
                raise ValueError("pos_encoding='learned' 必须指定 max_len")
            self.pos_emb = 0.02 * np.random.randn(self.max_len, self.dim_in)
        else:
            self.pos_emb = None
        _ = self.bulid_net(dim_in, list_num_hidden, list_act_funs, list_de_act_funs)

    # ---------- 构建网络 ----------
    def bulid_net(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs):
        prev_out = int(dim_in)
        for i in range(len(list_num_hidden)):
            lt = self.list_layer_types[i]
            layer = {'type': lt}

            if lt == 'dense':
                layer['w'] = 0.01 * np.random.randn(prev_out, list_num_hidden[i])
                layer['b'] = 0.1 * np.ones([1, list_num_hidden[i]])
                layer['act_fun']    = list_act_funs[i]
                layer['de_act_fun'] = list_de_act_funs[i]
                if self.list_residual[i]:
                    layer['residual'] = True
                    if prev_out != list_num_hidden[i]:
                        layer['w_res'] = 0.01 * np.random.randn(prev_out, list_num_hidden[i])
                        layer['b_res'] = np.zeros([1, list_num_hidden[i]])
                prev_out = list_num_hidden[i]

            elif lt == 'attn':
                D = prev_out
                if list_num_hidden[i] != D:
                    raise ValueError(f"attn 层 {i}: {list_num_hidden[i]} != {D}")
                layer = {'type': 'attn',
                        'ln':   LayerNorm(D),
                        'attn': SelfAttention(D, self.attn_num_heads)}
            elif lt == 'ffn':
                D = prev_out
                if list_num_hidden[i] != D:
                    raise ValueError(f"ffn 层 {i}: {list_num_hidden[i]} != {D}")
                d_ff = self.ffn_dim if self.ffn_dim is not None else 4 * D
                layer = {'type': 'ffn',
                        'ln': LayerNorm(D),
                        'w1': 0.02 * np.random.randn(D, d_ff),
                        'b1': np.zeros([1, d_ff]),
                        'w2': 0.02 * np.random.randn(d_ff, D),
                        'b2': np.zeros([1, D]),
                        'd_ff': d_ff,
                        'act_fun':    list_act_funs[i],
                        'de_act_fun': list_de_act_funs[i]}
            elif lt == 'pool':
                if list_num_hidden[i] != prev_out:
                    raise ValueError(
                        f"pool 层 {i}: list_num_hidden[{i}]={list_num_hidden[i]} 必须等于输入维度 {prev_out}")
                # 无参数
            
            else:
                raise ValueError(f"未知层类型: {lt}")

            self.layers[i] = layer
        return len(self.layers)

    # ---------- 前向 ----------
    def fead_forward(self, datas, laynames=None):
        datas = np.asarray(datas, dtype=float)
        dim_in = self.dim_in
        if datas.ndim == 1:
            if dim_in == 1:
                datas = datas.reshape(-1, 1)
            elif datas.shape[0] == dim_in:
                datas = datas.reshape(1, -1)
            else:
                raise ValueError(
                    f"输入 shape={datas.shape} 无法解释; 期望 (N,{dim_in}) 或 3D (N,T,{dim_in})")
        if datas.ndim == 2 and datas.shape[-1] != dim_in:
            raise ValueError(f"输入特征数 {datas.shape[-1]} != dim_in {dim_in}")
        if datas.ndim == 3 and datas.shape[-1] != dim_in:
            raise ValueError(f"3D 输入最后一维 {datas.shape[-1]} != dim_in {dim_in}")
        if datas.ndim > 3:
            raise ValueError(f"不支持的输入维度: {datas.ndim}D")

        # ---- 位置编码 (仅 3D 输入时加, 且只在最开始加一次) ----
        if datas.ndim == 3 and self.pos_encoding != 'none':
            T = datas.shape[1]
            if self.pos_encoding == 'sin':
                pe = _sinusoidal_pe(T, datas.shape[-1])       # (T, D)
            elif self.pos_encoding == 'learned':
                if T > self.max_len:
                    raise ValueError(
                        f"序列长度 T={T} 超过 max_len={self.max_len}")
                pe = self.pos_emb[:T]                          # (T, D)
            else:
                raise ValueError(f"未知 pos_encoding: {self.pos_encoding}")
            datas = datas + pe                                 # 广播到 (N, T, D)
        
        midValue = {}
        arr = np.sort(np.asarray(list(self.layers.keys())))
        h = datas
        for v in arr:
            layer = self.layers[v]
            lt = layer.get('type', 'dense')
            inputs = h

            if lt == 'dense':
                z = np.dot(inputs, layer['w']) + layer['b']
                h_act = layer['act_fun'](z)
                if layer.get('residual', False):
                    shortcut = (np.dot(inputs, layer['w_res']) + layer['b_res']
                                if 'w_res' in layer else inputs)
                    h = h_act + shortcut
                else:
                    h = h_act
                if laynames is not None and (laynames == 'all' or v in laynames):
                    midValue[v] = {'netIn': inputs, 'actIn': z, 'actOut': h_act}

            elif lt == 'attn':
                x_ln, ln_cache = layer['ln'].forward(inputs)
                a_out, attn_cache = layer['attn'].forward(x_ln) # ← 调 SelfAttention
                h = inputs + a_out
                if laynames is not None and (laynames == 'all' or v in laynames):
                    midValue[v] = {'netIn': inputs, 'ln_cache': ln_cache,
                                'attn_cache': attn_cache}
            elif lt == 'ffn':
                x_ln, ln_cache = layer['ln'].forward(inputs)
                z1 = np.dot(x_ln, layer['w1']) + layer['b1']
                a1 = layer['act_fun'](z1)
                y = np.dot(a1, layer['w2']) + layer['b2']
                h = inputs + y
                if laynames is not None and (laynames == 'all' or v in laynames):
                    midValue[v] = {'netIn': inputs, 'ln_cache': ln_cache,
                                'x_ln': x_ln, 'z1': z1, 'a1': a1}
            elif lt == 'pool':
                if inputs.ndim != 3:
                    raise ValueError(f"pool 层需要 3D 输入, 收到 shape={inputs.shape}")
                h = np.mean(inputs, axis=1)
                if laynames is not None and (laynames == 'all' or v in laynames):
                    midValue[v] = {'netIn': inputs, 'T': inputs.shape[1]}

            else:
                raise ValueError(f"未知层类型: {lt}")

        return h, midValue

    # ---------- 反向 ----------
    def back_boardcast(self, datas, labs, alpha=0.01, clip=5.0):
        output, midIn = self.fead_forward(datas, laynames='all')
        labs = np.asarray(labs, dtype=float)
        if labs.ndim == 1:
            labs = labs.reshape(-1, 1)

        loss = self.lossFunc(output, labs)
        delta_h = self.deLossFunc(output, labs)

        arr_desc = np.sort(np.asarray(list(self.layers.keys())))[::-1]
        delta_as, delta_hs, layer_grads = {}, {}, {}

        for v in arr_desc:
            layer = self.layers[v]
            lt = layer.get('type', 'dense')

            if lt == 'dense':
                z = midIn[v]['actIn']; a = midIn[v]['actOut']
                delta_hs[v] = delta_h
                delta_a = delta_h * layer['de_act_fun'](z, a)
                delta_as[v] = delta_a
                delta_inputs = np.dot(delta_a, layer['w'].T)
                if layer.get('residual', False):
                    if 'w_res' in layer:
                        delta_inputs = delta_inputs + np.dot(delta_h, layer['w_res'].T)
                    else:
                        delta_inputs = delta_inputs + delta_h
                delta_h = delta_inputs

            elif lt == 'attn':
                d_x_ln, grads_attn = layer['attn'].backward(delta_h, midIn[v]['attn_cache']) # ← 调 SelfAttention
                d_x_main, dg, db = layer['ln'].backward(d_x_ln, midIn[v]['ln_cache'])
                layer_grads[v] = {'attn': grads_attn, 'ln': {'gamma': dg, 'beta': db}}
                delta_h = delta_h + d_x_main
            elif lt == 'ffn':
                x_ln = midIn[v]['x_ln']
                z1   = midIn[v]['z1']
                a1   = midIn[v]['a1']

                d_y    = delta_h.copy()                       # ← 关键: 保存 dL/dy_ffn
                d_a1   = np.dot(d_y, layer['w2'].T)
                d_z1   = d_a1 * layer['de_act_fun'](z1, a1)
                d_x_ln = np.dot(d_z1, layer['w1'].T)

                d_x_main, dg, db = layer['ln'].backward(d_x_ln, midIn[v]['ln_cache'])
                layer_grads[v] = {'d_y': d_y, 'd_z1': d_z1,
                                'x_ln': x_ln, 'a1': a1,
                                'ln': {'gamma': dg, 'beta': db}}
                delta_h = delta_h + d_x_main                  # 残差 + 主通道
            elif lt == 'pool':
                X = midIn[v]['netIn']; T = midIn[v]['T']
                delta_h = np.repeat((delta_h / T)[:, None, :], T, axis=1)

            else:
                raise ValueError(f"未知层类型: {lt}")

        def _clip(a): return np.clip(a, -clip, clip)

        arr_asc = np.sort(np.asarray(list(self.layers.keys())))
        for v in arr_asc:
            layer = self.layers[v]
            lt = layer.get('type', 'dense')

            if lt == 'dense':
                inputs = midIn[v]['netIn']
                inputs_2d   = inputs.reshape(-1, inputs.shape[-1])
                delta_a_2d  = delta_as[v].reshape(-1, delta_as[v].shape[-1])
                dw = _clip(inputs_2d.T @ delta_a_2d)
                db = _clip(delta_a_2d.sum(axis=0, keepdims=True))
                layer['w'] -= alpha * dw
                layer['b'] -= alpha * db

                if layer.get('residual', False) and 'w_res' in layer:
                    dh = delta_hs[v].reshape(-1, delta_hs[v].shape[-1])
                    layer['w_res'] -= alpha * _clip(inputs_2d.T @ dh)
                    layer['b_res'] -= alpha * _clip(dh.sum(axis=0, keepdims=True))

            elif lt == 'attn':
                g = layer_grads[v]
                layer['attn'].apply_gradients(g['attn'], alpha, clip)
                layer['ln'].apply_gradients(g['ln'], alpha, clip)
            elif lt == 'ffn':
                g = layer_grads[v]
                x_ln_2d = g['x_ln'].reshape(-1, g['x_ln'].shape[-1])
                a1_2d   = g['a1'].reshape(-1, g['a1'].shape[-1])
                d_z1_2d = g['d_z1'].reshape(-1, g['d_z1'].shape[-1])
                d_y_2d  = g['d_y'].reshape(-1, g['d_y'].shape[-1])      # ← 用 d_y, 不用 d_a1

                layer['w1'] -= alpha * _clip(x_ln_2d.T @ d_z1_2d)       # (16, N*T)@(N*T, 32) = (16, 32) ✓
                layer['b1'] -= alpha * _clip(d_z1_2d.sum(axis=0, keepdims=True))
                layer['w2'] -= alpha * _clip(a1_2d.T @ d_y_2d)          # (32, N*T)@(N*T, 16) = (32, 16) ✓
                layer['b2'] -= alpha * _clip(d_y_2d.sum(axis=0, keepdims=True))
                layer['ln'].apply_gradients(g['ln'], alpha, clip)
            elif lt == 'pool':
                pass
        # ---- 可学习位置编码的梯度更新 ----
        if self.pos_encoding == 'learned' and datas.ndim == 3:
            T = datas.shape[1]
            # delta_h 此时是 dL/d(加了PE的输入), 与 dL/d(原始输入) 相同
            # 对 batch 求和就是 pos_emb[:T] 的梯度
            d_pos = delta_h.sum(axis=0)                        # (T, D)
            self.pos_emb[:T] -= alpha * np.clip(d_pos, -clip, clip)
        return loss, output

    # ---------- 训练 ----------
    def train(self, data_train, labs_train, epoch=500, batchSize=10,
              alpha=0.01, verbose=True):
        data_train = np.asarray(data_train, dtype=float)
        labs_train = np.asarray(labs_train)
        N = data_train.shape[0]

        if self.tfOneHot == True and (labs_train.ndim == 1 or
                                      (labs_train.ndim == 2 and labs_train.shape[1] == 1)):
            lab_train_onehot = MyNNet.tfOneHot(labs_train.ravel())
        else:
            lab_train_onehot = labs_train

        batchSize = min(batchSize, N)
        N_batch = max(1, (N + batchSize - 1) // batchSize)

        loss_sum = 0.0
        for i in range(epoch):
            rand_index = np.random.permutation(N).tolist()
            loss_sum = 0.0; loss_n = 0
            for j in range(N_batch):
                start = j * batchSize
                end = min((j + 1) * batchSize, N)
                index = rand_index[start:end]
                loss, _ = self.back_boardcast(
                    data_train[index], lab_train_onehot[index], alpha=alpha)
                loss_sum += loss; loss_n += len(index)

            if verbose and i % 100 == 0:
                output, _ = self.fead_forward(datas=data_train)
                avg = loss_sum / max(1, loss_n)
                if self.tfOneHot == True:
                    y_hat = np.argmax(output, axis=1)
                    y = np.argmax(lab_train_onehot, axis=1)
                    print(f"epoch {i}: loss: {avg:.4f}, acc: {np.mean(y_hat == y):.4f}")
                else:
                    print(f"epoch {i}: loss: {avg:.4f}")
        return loss_sum

    def test_category_acc(self, datas, labs_true):
        output, _ = self.fead_forward(datas)
        lab_det = np.argmax(output, axis=1)
        labs_true = np.argmax(labs_true, axis=1)
        return np.mean(lab_det != labs_true)

    # ========== 保存 / 读取 ==========
    @staticmethod
    def _base_path(path):
        low = path.lower()
        for suf in ('.npz', '.pkl', '.py', '.json'):
            if low.endswith(suf):
                return path[:-len(suf)]
        return path

    @staticmethod
    def _ensure_dir(file_path):
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)

    def _build_structure_cfg(self):
        return {
            'format_version'  : 2,
            'tfOneHot'        : bool(self.tfOneHot),
            'dim_in'          : self.dim_in,
            'list_num_hidden' : list(self.list_num_hidden),
            'list_act'        : [F.name_of(f) for f in self.list_act_funs],
            'list_de_act'     : [F.name_of(f) for f in self.list_de_act_funs],
            'loss'            : F.name_of(self.lossFunc),
            'de_loss'         : F.name_of(self.deLossFunc),
            'list_residual'   : list(self.list_residual),
            'list_layer_types': list(self.list_layer_types),
            'attn_num_heads'  : self.attn_num_heads,
            'pos_encoding': self.pos_encoding,
            'max_len'     : self.max_len,
            'ffn_dim'     : self.ffn_dim,
        }

    def save_structure(self, path):
        base = self._base_path(path)
        sf = base + '.json'
        self._ensure_dir(sf)
        with open(sf, 'w', encoding='utf-8') as f:
            json.dump(self._build_structure_cfg(), f, ensure_ascii=False, indent=2)
        return sf

    def _collect_params(self):
        arrays = {}
        for i in range(len(self.layers)):
            layer = self.layers[i]                       # 变量改名
            lt = layer.get('type', 'dense')
            if lt == 'dense':
                arrays[f'L{i}_w'] = layer['w']           # key 里的 L 是字面量, 不变
                arrays[f'L{i}_b'] = layer['b']
                if 'w_res' in layer:
                    arrays[f'L{i}_w_res'] = layer['w_res']
                    arrays[f'L{i}_b_res'] = layer['b_res']
            elif lt == 'attn':
                for k, v in layer['attn'].get_params().items():
                    arrays[f'L{i}_attn_{k}'] = v
                for k, v in layer['ln'].get_params().items():
                    arrays[f'L{i}_ln_{k}'] = v
            elif lt == 'ffn':
                for k in ('w1', 'b1', 'w2', 'b2'):
                    arrays[f'L{i}_{k}'] = layer[k]
                for k, v in layer['ln'].get_params().items():
                    arrays[f'L{i}_ln_{k}'] = v
        return arrays

    def save_params(self, path, fmt='npz', compress=True):
        fmt = fmt.lower()
        if fmt not in _PARAM_FMTS:
            raise ValueError(f"fmt 只支持 {_PARAM_FMTS}, 收到: {fmt}")
        base = self._base_path(path)
        arrays = self._collect_params()
        file = base + '_params.json' if fmt == 'json' else base + '.' + fmt
        self._ensure_dir(file)
        if fmt == 'npz':
            (np.savez_compressed if compress else np.savez)(file, **arrays)
        elif fmt == 'pkl':
            with open(file, 'wb') as f:
                pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif fmt == 'json':
            with open(file, 'w', encoding='utf-8') as f:
                json.dump({k: v.tolist() for k, v in arrays.items()}, f)
        elif fmt == 'py':
            with open(file, 'w', encoding='utf-8') as f:
                f.write("# Auto-generated by MyNNet.save_params (fmt='py')\n")
                f.write("PARAMS = ")
                f.write(repr({k: v.tolist() for k, v in arrays.items()}))
                f.write("\n")
        return file

    @staticmethod
    def _load_params_file(file_path):
        ext = os.path.splitext(file_path)[1].lstrip('.').lower()
        if ext == 'npz':
            with np.load(file_path) as d:
                return {k: d[k].copy() for k in d.files}
        elif ext == 'pkl':
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            return {k: np.asarray(v) for k, v in data.items()}
        elif ext == 'json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return {k: np.asarray(v, dtype=float) for k, v in data.items()}
        elif ext == 'py':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            data = ast.literal_eval(text[text.index('=') + 1:].strip())
            return {k: np.asarray(v, dtype=float) for k, v in data.items()}
        else:
            raise ValueError(f"不支持的参数文件后缀: .{ext}")

    @staticmethod
    def _find_params_file(base):
        for f in (base + '.npz', base + '.pkl', base + '.py', base + '_params.json'):
            if os.path.exists(f):
                return f
        raise FileNotFoundError(f"找不到参数文件, 已查找 {base}.(npz|pkl|py|_params.json)")

    @classmethod
    def load_model(cls, structure_path, params_path=None):
        base = cls._base_path(structure_path)
        with open(base + '.json', 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        if params_path is None:
            params_path = cls._find_params_file(base)
        arrays = cls._load_params_file(params_path)

        nnet = cls(
            dim_in=cfg['dim_in'],
            list_num_hidden=cfg['list_num_hidden'],
            list_act_funs=[F.get(n) for n in cfg['list_act']],
            list_de_act_funs=[F.get(n) for n in cfg['list_de_act']],
            lossFunc=F.get(cfg['loss']),
            deLossFunc=F.get(cfg['de_loss']),
            tfOneHot=cfg.get('tfOneHot', False),
            list_residual=cfg.get('list_residual', None),
            list_layer_types=cfg.get('list_layer_types', None),
            attn_num_heads=cfg.get('attn_num_heads', 1),
            pos_encoding=cfg.get('pos_encoding', 'none'),
            max_len=cfg.get('max_len', None),
            ffn_dim=cfg.get('ffn_dim', None),
        )

        for i in range(len(cfg['list_num_hidden'])):
            layer = nnet.layers[i]                       # 变量改名
            lt = layer.get('type', 'dense')
            if lt == 'dense':
                layer['w'] = np.asarray(arrays[f'L{i}_w'], dtype=float)
                layer['b'] = np.asarray(arrays[f'L{i}_b'], dtype=float)
                if f'L{i}_w_res' in arrays:
                    layer['w_res'] = np.asarray(arrays[f'L{i}_w_res'], dtype=float)
                    layer['b_res'] = np.asarray(arrays[f'L{i}_b_res'], dtype=float)
            elif lt == 'attn':
                layer['attn'].set_params(
                    {k: arrays[f'L{i}_attn_{k}'] for k in layer['attn'].get_params()})
                layer['ln'].set_params(
                    {k: arrays[f'L{i}_ln_{k}']   for k in layer['ln'].get_params()})
            elif lt == 'ffn':
                for k in ('w1', 'b1', 'w2', 'b2'):
                    layer[k] = np.asarray(arrays[f'L{i}_{k}'], dtype=float)
                layer['ln'].set_params(
                    {k: arrays[f'L{i}_ln_{k}'] for k in layer['ln'].get_params()})
        return nnet

if __name__=="__main__":
    from IPython import embed
    def load_dataset_iris(file_data,N_train):
        # 数据读取
        datas = np.loadtxt(file_data,dtype = np.float64, delimiter = ',',usecols=(0,1,2,3))
        labs = np.loadtxt(file_data,dtype = str, delimiter = ',',usecols=(4))
        N,D = np.shape(datas)
        N_test = N-N_train
        unqiue_labs = np.unique(labs).tolist()
        
        dic_str2index={}
        dic_index2str={}
        for i in range(len(unqiue_labs)):
            lab_str = unqiue_labs[i]
            dic_str2index[lab_str] =i
            dic_index2str[i]=lab_str
        
        labs_onehot = np.zeros([N,len(unqiue_labs)])
        for i in range(N):
            labs_onehot[i,dic_str2index[labs[i]]]=1
        
        perm = np.random.permutation(N)
        index_train = perm[:N_train]
        index_test = perm[N_train:]

        data_train = datas[index_train,:]
        lab_train_onehot = labs_onehot[index_train,:]

        data_test = datas[index_test,:]
        lab_test_onehot = labs_onehot[index_test]

        return data_train,lab_train_onehot,data_test,lab_test_onehot,dic_index2str

    # file_data = "D:/pyprj/cv2/mydata/iris.data"
    # data_train,lab_train_onehot,data_test,lab_test_onehot,dic_index2str =load_dataset_iris(file_data,100)

    # 归一化 ,注意力网络的普通测验
    # mu = data_train.mean(axis=0); sd = data_train.std(axis=0) + 1e-8
    # X_train_3d = ((data_train - mu) / sd).reshape(-1, 4, 1)   # (N, 4, 1)
    # X_test_3d  = ((data_test  - mu) / sd).reshape(-1, 4, 1)
    # y_train = np.argmax(lab_train_onehot, axis=1)
    # y_test  = np.argmax(lab_test_onehot,  axis=1)
    # nnet = MyNNet(
    #     dim_in=1,                        # 每个 token 只有 1 维
    #     list_num_hidden  = [16, 16, 16, 8, 3],
    #     list_act_funs    = [F.relu, F.no_active, F.no_active, F.relu, F.no_active],
    #     list_de_act_funs = [F.de_relu, F.de_no_active, F.de_no_active, F.de_relu, F.de_no_active],
    #     lossFunc=F.loss_CE,
    #     deLossFunc=F.de_loss_CE,
    #     tfOneHot=True,
    #     list_residual=[False, False, False, False, False],
    #     list_layer_types = ['dense', 'attn', 'pool', 'dense', 'dense'],attn_num_heads=2
    # )
    # nnet.train(X_train_3d, y_train, epoch=1000, batchSize=16, alpha=1e-3)
    # err = nnet.test_category_acc(X_test_3d, lab_test_onehot)
    # print(f"test err: {err:.4f}")

    # 单个 attention 跑前向
    # attn = SelfAttention(d_model=16, num_heads=4)
    # X = np.random.randn(8, 10, 16)                 # (N, T, D)
    # out, cache = attn.forward(X)
    # print(out.shape)                               # (8, 10, 16)
    # # 单独跑一步反向
    # dO = np.random.randn(*out.shape)
    # dX, grads = attn.backward(dO, cache)
    # print(dX.shape, {k: v.shape for k, v in grads.items()})
    # # 单独更新
    # attn.apply_gradients(grads, alpha=1e-3)
    # # 存取
    # p = attn.get_params()
    # attn2 = SelfAttention(d_model=16, num_heads=4)
    # attn2.set_params(p)                            # 权重可完全恢复
    
    #数值梯度检查（独立测试的关键）
    def numerical_grad_check(attn, X, eps=1e-6):
        """用有限差分验证 SelfAttention.backward 是否正确。"""
        # 用随机权重定义 loss = sum(out * R) 的形式, 便于对任意输出算梯度
        R = np.random.randn(*X.shape)              # 任意固定的"上游梯度"
        out, cache = attn.forward(X)
        loss0 = np.sum(out * R)
        dX_analytic, grads_analytic = attn.backward(R, cache)

        # 检查 dX
        dX_num = np.zeros_like(X)
        it = np.nditer(X, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            old = X[idx]
            X[idx] = old + eps; l1 = np.sum(attn.forward(X)[0] * R)
            X[idx] = old - eps; l2 = np.sum(attn.forward(X)[0] * R)
            X[idx] = old
            dX_num[idx] = (l1 - l2) / (2 * eps)
            it.iternext()
        err_x = np.max(np.abs(dX_num - dX_analytic))

        # 检查每个参数
        errs = {}
        for k in attn._PARAM_KEYS:
            arr = getattr(attn, k)
            dnum = np.zeros_like(arr)
            it = np.nditer(arr, flags=['multi_index'])
            while not it.finished:
                idx = it.multi_index
                old = arr[idx]
                arr[idx] = old + eps; l1 = np.sum(attn.forward(X)[0] * R)
                arr[idx] = old - eps; l2 = np.sum(attn.forward(X)[0] * R)
                arr[idx] = old
                dnum[idx] = (l1 - l2) / (2 * eps)
                it.iternext()
            errs[k] = np.max(np.abs(dnum - grads_analytic[k]))
        return err_x, errs
    # 运行
    # np.random.seed(0)
    # attn = SelfAttention(d_model=4, num_heads=2, init_scale=0.1)
    # X = np.random.randn(2, 3, 4)
    # err_x, errs = numerical_grad_check(attn, X)
    # print("dX err :", err_x)
    # print("grad err:", errs)
    # 期望: 全部 < 1e-6

    # 注意力网络
    # nnet = MyNNet(
    #     dim_in=16,                                # d_model
    #     list_num_hidden = [16, 16, 16, 16, 16, 3],
    #     list_act_funs   = [F.no_active, F.gelu, F.no_active, F.gelu, F.no_active, F.no_active],
    #     list_de_act_funs= [F.de_no_active, F.de_gelu, F.de_no_active, F.de_gelu, F.de_no_active, F.de_no_active],
    #     lossFunc=F.loss_CE, deLossFunc=F.de_loss_CE,
    #     tfOneHot=True,
    #     list_layer_types= ['attn', 'ffn', 'attn', 'ffn', 'pool', 'dense'],
    #     attn_num_heads   = 4,                    # D=16 -> d_head=4
    #     pos_encoding     = 'sin',
    #     ffn_dim          = 32,                   # 中间扩增 2x, 也可以 None 用 4x=64
    # )
    # X = np.random.randn(100, 10, 16)             # (N, T, D)
    # y = np.random.randint(0, 3, size=100)
    # nnet.train(X, y, epoch=200, batchSize=16, alpha=1e-3)

    # embed()
    
    from torchvision import datasets, transforms
    import MyNNetFunc as F
    # from my_nnet import MyNNet

    # ---------- 1. 加载数据 ----------
    # 只保留 ToTensor，Normalize 用 numpy 手动做(等价、更快)
    transform = transforms.Compose([transforms.ToTensor()])
    root = 'D:/pyprj/cv2/NeuralNetwork/transformer/data'

    train_dataset = datasets.MNIST(root=root, train=True,  download=False, transform=transform)
    test_dataset  = datasets.MNIST(root=root, train=False, download=False, transform=transform)

    # .data 是 uint8 tensor (N,28,28); .targets 是 int64 (N,)
    # 直接取属性比逐个 __getitem__ 快 100 倍以上
    X_train = train_dataset.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_train = train_dataset.targets.numpy()
    X_test  = test_dataset.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_test  = test_dataset.targets.numpy()

    # 与你原 transform 里 (0.1307, 0.3081) 等价
    X_train = (X_train - 0.1307) / 0.3081
    X_test  = (X_test  - 0.1307) / 0.3081

    print(f"train: {X_train.shape}, test: {X_test.shape}")
    
    # ---------- 2. 构建 MLP 网络----------
    nnet = MyNNet(
        dim_in=784,
        list_num_hidden=[256, 128, 10],
        list_act_funs   =[F.relu, F.relu, F.no_active],
        list_de_act_funs=[F.de_relu, F.de_relu, F.de_no_active],
        lossFunc=F.loss_CE, deLossFunc=F.de_loss_CE,
        tfOneHot=True,
        list_layer_types=['dense', 'dense', 'dense'],
    )
    if os.path.exists("D:/pyprj/cv2/models/mnist.npz"):
        nnet = MyNNet.load_model(structure_path="D:/pyprj/cv2/models/mnist.json",params_path="D:/pyprj/cv2/models/mnist.npz")
    else:
        # ---------- 3. 训练 ----------
        nnet.train(X_train, y_train, epoch=30, batchSize=128, alpha=1e-3, verbose=True)
        nnet.save_structure(path="D:/pyprj/cv2/models/mnist")
        nnet.save_params(path="D:/pyprj/cv2/models/mnist")
    # ---------- 4. 评估 ----------
    output, _ = nnet.fead_forward(X_test)
    y_hat = np.argmax(output, axis=1)
    test_acc = np.mean(y_hat == y_test)
    print(f"Test accuracy: {test_acc:.4f}")
    embed()
    import matplotlib.pyplot as plt
    fig,axs = plt.subplots(1,1)
    axs.imshow(X_test[0].reshape(28,28))
    plt.show()
    
    
    # #然后使用注意力网络
    # # (N, 28, 28): T=28, D=28
    # X_train_seq = X_train.reshape(-1, 28, 28)
    # X_test_seq  = X_test.reshape(-1, 28, 28)

    # nnet = MyNNet(
    #     dim_in=28,
    #     list_num_hidden = [28, 28, 28, 28, 28, 10],
    #     list_act_funs   = [F.no_active, F.gelu, F.no_active, F.gelu, F.no_active, F.no_active],
    #     list_de_act_funs= [F.de_no_active, F.de_gelu, F.de_no_active, F.de_gelu, F.de_no_active, F.de_no_active],
    #     lossFunc=F.loss_CE, deLossFunc=F.de_loss_CE,
    #     tfOneHot=True,
    #     list_residual=[False]*6,
    #     list_layer_types=['attn', 'ffn', 'attn', 'ffn', 'pool', 'dense'],
    #     attn_num_heads=4,
    #     pos_encoding='sin',
    #     ffn_dim=64,
    # )
    # nnet.train(X_train_seq, y_train, epoch=20, batchSize=128, alpha=1e-3, verbose=True)

    # output, _ = nnet.fead_forward(X_test_seq)
    # test_acc = np.mean(np.argmax(output, axis=1) == y_test)
    # print(f"Attn Test accuracy: {test_acc:.4f}")