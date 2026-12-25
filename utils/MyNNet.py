# my_nnet.py
import os
import ast
import json
import pickle
import numpy as np
from utils import MyNNetFunc as F
from utils.MyNNetData import tfOneHot as _tfOneHot
"""手写神经网络"""
_PARAM_FMTS = ('npz', 'pkl', 'py', 'json')
class MyNNet():
    """自定义神经网络: 支持残差(ResNet)连接、结构与参数分离保存; 构建网络可以固定随机参数种子"""

    # ---------- 向后兼容别名 (保持 MyNNet.relu 等老写法可用) ----------
    sigmod       = staticmethod(F.sigmod)
    de_sigmoid   = staticmethod(F.de_sigmoid)
    mysin        = staticmethod(F.mysin)
    de_mysin     = staticmethod(F.de_mysin)
    mycos        = staticmethod(F.mycos)
    de_mycos     = staticmethod(F.de_mycos)
    sincos       = staticmethod(F.sincos)
    de_sincos    = staticmethod(F.de_sincos)
    mysqu        = staticmethod(F.mysqu)
    de_mysqu     = staticmethod(F.de_mysqu)
    relu         = staticmethod(F.relu)
    de_relu      = staticmethod(F.de_relu)
    no_active    = staticmethod(F.no_active)
    de_no_active = staticmethod(F.de_no_active)
    loss_L2      = staticmethod(F.loss_L2)
    de_loss_L2   = staticmethod(F.de_loss_L2)
    loss_CE      = staticmethod(F.loss_CE)
    de_loss_CE   = staticmethod(F.de_loss_CE)
    tfOneHot     = staticmethod(_tfOneHot)

    # ---------- 构造 / 网络构建 ----------
    def __init__(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs,
                 lossFunc, deLossFunc, tfOneHot=False, list_residual=None):
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        if list_residual is None:
            list_residual = [False] * len(list_num_hidden)
        assert len(list_residual) == len(list_num_hidden), \
            "list_residual 长度必须与 list_num_hidden 一致"
        self.list_residual = list(list_residual)
        _ = self.bulid_net(dim_in=dim_in, list_num_hidden=list_num_hidden,
                           list_act_funs=list_act_funs,
                           list_de_act_funs=list_de_act_funs,list_residual=list_residual)

    def bulid_net(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs,list_residual=None, fixSeed=None):
        if list_residual is not None:
            self.list_residual = list_residual
        if fixSeed is not None:
            rng = np.random.default_rng(seed=fixSeed)
        for i in range(len(list_num_hidden)):
            layer = self.layers.get(i,{}) #为了保障重建网络而导致不一致。
            
            dim_in_cur  = dim_in if i == 0 else list_num_hidden[i - 1]
            dim_out_cur = list_num_hidden[i]
            if fixSeed is not None:
                layer["w"] = 0.01 * rng.standard_normal((dim_in_cur, dim_out_cur))
            else:
                layer["w"] = 0.01 * np.random.randn(dim_in_cur, dim_out_cur)
            layer["b"] = 0.1 * np.ones([1, dim_out_cur])
            layer["act_fun"]    = list_act_funs[i]
            layer["de_act_fun"] = list_de_act_funs[i]

            if self.list_residual[i]:
                layer["residual"] = True
                if dim_in_cur != dim_out_cur:
                    if fixSeed is not None:
                        layer["w_res"] = 0.01 * rng.standard_normal((dim_in_cur, dim_out_cur))
                    else:
                        layer["w_res"] = 0.01 * np.random.randn(dim_in_cur, dim_out_cur)
                    layer["b_res"] = np.zeros([1, dim_out_cur])
            self.layers[i] = layer
            
        return len(self.layers.keys())

    # ---------- 前向 ----------
    def fead_forward(self, datas, laynames=None):
        datas = np.asarray(datas, dtype=float)
        dim_in = self.layers[0]['w'].shape[0]
        if datas.ndim == 1:
            if dim_in == 1:
                datas = datas.reshape(-1, 1)
            elif datas.shape[0] == dim_in:
                datas = datas.reshape(1, -1)
        if datas.ndim != 2 or datas.shape[1] != dim_in:
            raise ValueError(
                f"输入 shape={datas.shape} 与第一层权重 {self.layers[0]['w'].shape} 不匹配; "
                f"期望 (N, {dim_in})")

        midValue = {}
        arr = np.sort(np.asarray(list(self.layers.keys())))
        h = datas
        for v in arr:
            layer = self.layers[v]
            inputs = h
            z = np.dot(inputs, layer["w"]) + layer["b"]
            h_act = layer['act_fun'](z)

            if layer.get("residual", False):
                if "w_res" in layer:
                    shortcut = np.dot(inputs, layer["w_res"]) + layer["b_res"]
                else:
                    shortcut = inputs
                h = h_act + shortcut
            else:
                h = h_act

            if laynames is not None:
                if laynames == 'all' or (v in laynames):
                    midValue[v] = {'netIn': inputs, 'actIn': z, 'actOut': h_act}
        return h, midValue

    # ---------- 反向 ----------
    def back_boardcast(self, datas, labs, alpha=0.01, clip=5.0):
        output, midIn = self.fead_forward(datas, laynames='all')
        labs = np.asarray(labs, dtype=float)
        if labs.ndim == 1:
            labs = labs.reshape(-1, 1)
        loss = self.lossFunc(output, labs)
        delta_h = self.deLossFunc(output, labs)          # 本层输出的梯度

        arr_desc = np.sort(np.asarray(list(self.layers.keys())))[::-1]
        delta_as, delta_hs = {}, {} # 各层
        for v in arr_desc:
            layer = self.layers[v]
            z = midIn[v]['actIn']
            a = midIn[v]['actOut']
            delta_hs[v] = delta_h                        # 存"对本层输出的梯度"，供 w_res 更新
            delta_a = delta_h * layer["de_act_fun"](z, a)
            delta_as[v] = delta_a

            delta_inputs = np.dot(delta_a, layer["w"].T)
            if layer.get("residual", False):
                if "w_res" in layer:
                    delta_inputs = delta_inputs + np.dot(delta_h, layer["w_res"].T)
                else:
                    delta_inputs = delta_inputs + delta_h
            delta_h = delta_inputs                       # 传给上一层作为其"输出梯度"

        def _clip(a): return np.clip(a, -clip, clip)
        arr_asc = np.sort(np.asarray(list(self.layers.keys())))
        for v in arr_asc:
            layer  = self.layers[v]
            inputs = midIn[v]['netIn']
            dw = _clip(np.dot(inputs.T, delta_as[v]))
            db = _clip(np.sum(delta_as[v], axis=0, keepdims=True))
            layer["w"] -= alpha * dw
            layer["b"] -= alpha * db

            if layer.get("residual", False) and "w_res" in layer:
                dw_res = _clip(np.dot(inputs.T, delta_hs[v]))
                db_res = _clip(np.sum(delta_hs[v], axis=0, keepdims=True))
                layer["w_res"] -= alpha * dw_res
                layer["b_res"] -= alpha * db_res
        return loss, output

    # ---------- 训练 ----------
    def train(self, data_train, labs_train, epoch=500, batchSize=10, alpha=0.01):
        N, dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MyNNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train

        N_batch = N // batchSize if N % batchSize == 0 else N // batchSize + 1
        loss_sum = 0
        for i in range(epoch):
            rand_index = np.random.permutation(N).tolist()
            loss_sum = 0
            for j in range(N_batch):
                index = rand_index[j * batchSize:(j + 1) * batchSize]
                loss, _ = self.back_boardcast(
                    data_train[index], lab_train_onehot[index], alpha=alpha)
                loss_sum += loss

            if i % 100 == 0:
                output, _ = self.fead_forward(datas=data_train)
                if self.tfOneHot == True:
                    y_hat = np.argmax(output, axis=1)
                    y = np.argmax(lab_train_onehot, axis=1)
                    print(f"epoch {i}: loss: {loss:.4f}, acc: {np.mean(y_hat == y):.4f}")
                else:
                    print(f"epoch {i}: loss: {loss:.4f}")
        return loss_sum

    # ---------- 评估 ----------
    def test_category_acc(self, datas, labs_true):
        output, _ = self.fead_forward(datas)      # 修复: 原版未解包
        lab_det = np.argmax(output, axis=1)
        labs_true = np.argmax(labs_true, axis=1)
        N_error = np.where(np.abs(labs_true - lab_det) > 0)[0].shape[0]
        return N_error / np.shape(datas)[0]

    # ==================== 保存 / 读取 ====================

    @staticmethod
    def _base_path(path):
        low = path.lower()
        for suf in ('.npz', '.pkl', '.py', '.json'):
            if low.endswith(suf):
                return path[:-len(suf)]
        return path

    @staticmethod
    def _ensure_dir(file_path):
        d = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(d, exist_ok=True)

    # ---------- 结构 json ----------
    def _build_structure_cfg(self):
        n = len(self.layers)
        return {
            'format_version'  : 1,
            'tfOneHot'        : bool(self.tfOneHot),
            'dim_in'          : int(self.layers[0]['w'].shape[0]),
            'list_num_hidden' : [int(self.layers[i]['w'].shape[1]) for i in range(n)],
            'list_act'        : [F.name_of(self.layers[i]['act_fun'])    for i in range(n)],
            'list_de_act'     : [F.name_of(self.layers[i]['de_act_fun']) for i in range(n)],
            'loss'            : F.name_of(self.lossFunc),
            'de_loss'         : F.name_of(self.deLossFunc),
            'list_residual'   : [bool(self.layers[i].get('residual', False)) for i in range(n)],
        }

    def save_structure(self, path):
        """保存网络结构到 <base>.json, 返回结构文件路径。"""
        base = self._base_path(path)
        struct_file = base + '.json'
        self._ensure_dir(struct_file)
        with open(struct_file, 'w', encoding='utf-8') as f:
            json.dump(self._build_structure_cfg(), f, ensure_ascii=False, indent=2)
        return struct_file

    # ---------- 参数 ----------
    def _collect_params(self):
        arrays = {}
        for i in range(len(self.layers)):
            L = self.layers[i]
            arrays[f'L{i}_w'] = L['w']
            arrays[f'L{i}_b'] = L['b']
            if 'w_res' in L:
                arrays[f'L{i}_w_res'] = L['w_res']
                arrays[f'L{i}_b_res'] = L['b_res']
        return arrays

    def save_params(self, path, fmt='npz', compress=True):
        """保存网络参数。

        参数:
            path     : 基础路径 (可带 .npz/.pkl/.py/.json 后缀, 会被去掉)
            fmt      : 'npz' | 'pkl' | 'py' | 'json'
            compress : 仅对 npz 生效
        返回: 实际写入的参数文件路径

        命名:
            npz/pkl/py -> <base>.<fmt>
            json       -> <base>_params.json  (避免与结构 <base>.json 冲突)
        """
        fmt = fmt.lower()
        if fmt not in _PARAM_FMTS:
            raise ValueError(f"fmt 只支持 {_PARAM_FMTS}, 收到: {fmt}")

        base = self._base_path(path)
        arrays = self._collect_params()

        file = base + '_params.json' if fmt == 'json' else base + '.' + fmt
        self._ensure_dir(file)

        if fmt == 'npz':
            if compress:
                np.savez_compressed(file, **arrays)
            else:
                np.savez(file, **arrays)
        elif fmt == 'pkl':
            with open(file, 'wb') as f:
                pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif fmt == 'json':
            with open(file, 'w', encoding='utf-8') as f:
                json.dump({k: v.tolist() for k, v in arrays.items()}, f)
        elif fmt == 'py':
            with open(file, 'w', encoding='utf-8') as f:
                f.write("# Auto-generated by MyNNet.save_params (fmt='py')\n")
                f.write("# 注意: py 文本格式体积大、解析慢、exec 有风险, 仅建议小模型/教学使用\n")
                f.write("PARAMS = ")
                f.write(repr({k: v.tolist() for k, v in arrays.items()}))
                f.write("\n")
        return file

    # ---------- 参数读取(按后缀分发) ----------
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
            idx = text.index('=')
            data = ast.literal_eval(text[idx + 1:].strip())
            return {k: np.asarray(v, dtype=float) for k, v in data.items()}
        else:
            raise ValueError(f"不支持的参数文件后缀: .{ext}")

    @staticmethod
    def _find_params_file(base):
        candidates = [base + '.npz', base + '.pkl', base + '.py', base + '_params.json']
        for f in candidates:
            if os.path.exists(f):
                return f
        raise FileNotFoundError(
            f"在 {base} 附近找不到参数文件, 已查找: {candidates}")

    # ---------- 整体加载 ----------
    @classmethod
    def load_model(cls, structure_path, params_path=None):
        """读取模型。
        参数:
            structure_path : 结构 json 路径 (或 base 路径, 会自动补 .json)
            params_path    : 参数文件路径; 为 None 时按
                             <base>.npz/.pkl/.py/_params.json 探测
        返回: MyNNet 实例
        """
        base = cls._base_path(structure_path)
        struct_file = base + '.json'
        with open(struct_file, 'r', encoding='utf-8') as f:
            cfg = json.load(f)

        if params_path is None:
            params_path = cls._find_params_file(base)
        arrays = cls._load_params_file(params_path)

        act_funs    = [F.get(n) for n in cfg['list_act']]
        de_act_funs = [F.get(n) for n in cfg['list_de_act']]
        lossFunc    = F.get(cfg['loss'])
        deLossFunc  = F.get(cfg['de_loss'])

        nnet = cls(
            dim_in=cfg['dim_in'],
            list_num_hidden=cfg['list_num_hidden'],
            list_act_funs=act_funs,
            list_de_act_funs=de_act_funs,
            lossFunc=lossFunc,
            deLossFunc=deLossFunc,
            tfOneHot=cfg.get('tfOneHot', False),
            list_residual=cfg.get('list_residual', None),
        )

        for i in range(len(cfg['list_num_hidden'])):
            nnet.layers[i]['w'] = np.asarray(arrays[f'L{i}_w'], dtype=float)
            nnet.layers[i]['b'] = np.asarray(arrays[f'L{i}_b'], dtype=float)
            if f'L{i}_w_res' in arrays:
                nnet.layers[i]['w_res'] = np.asarray(arrays[f'L{i}_w_res'], dtype=float)
                nnet.layers[i]['b_res'] = np.asarray(arrays[f'L{i}_b_res'], dtype=float)
        return nnet

class MyNNet2():
    """自定义神经网络: 支持残差(ResNet)连接、结构与参数分离保存。没有随机数seed
    先使用myfit 进行"""

    # ---------- 向后兼容别名 (保持 MyNNet.relu 等老写法可用) ----------
    sigmod       = staticmethod(F.sigmod)
    de_sigmoid   = staticmethod(F.de_sigmoid)
    mysin        = staticmethod(F.mysin)
    de_mysin     = staticmethod(F.de_mysin)
    mycos        = staticmethod(F.mycos)
    de_mycos     = staticmethod(F.de_mycos)
    sincos        = staticmethod(F.sincos)
    de_sincos     = staticmethod(F.de_sincos)
    relu         = staticmethod(F.relu)
    de_relu      = staticmethod(F.de_relu)
    no_active    = staticmethod(F.no_active)
    de_no_active = staticmethod(F.de_no_active)
    loss_L2      = staticmethod(F.loss_L2)
    de_loss_L2   = staticmethod(F.de_loss_L2)
    loss_CE      = staticmethod(F.loss_CE)
    de_loss_CE   = staticmethod(F.de_loss_CE)
    tfOneHot     = staticmethod(_tfOneHot)

    # ---------- 构造 / 网络构建 ----------
    def __init__(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs,
                 lossFunc, deLossFunc, tfOneHot=False, list_residual=None):
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        if list_residual is None:
            list_residual = [False] * len(list_num_hidden)
        assert len(list_residual) == len(list_num_hidden), \
            "list_residual 长度必须与 list_num_hidden 一致"
        self.list_residual = list(list_residual)
        _ = self.bulid_net(dim_in=dim_in, list_num_hidden=list_num_hidden,
                           list_act_funs=list_act_funs,
                           list_de_act_funs=list_de_act_funs)

    def bulid_net(self, dim_in, list_num_hidden, list_act_funs, list_de_act_funs):
        for i in range(len(list_num_hidden)):
            layer = {}
            dim_in_cur  = dim_in if i == 0 else list_num_hidden[i - 1]
            
            dim_out_cur = list_num_hidden[i]

            layer["w"] = 0.01 * np.random.randn(dim_in_cur, dim_out_cur)
            layer["b"] = 0.1 * np.ones([1, dim_out_cur])
            layer["act_fun"]    = list_act_funs[i]
            layer["de_act_fun"] = list_de_act_funs[i]

            if self.list_residual[i]:
                layer["residual"] = True
                if dim_in_cur != dim_out_cur:
                    layer["w_res"] = 0.01 * np.random.randn(dim_in_cur, dim_out_cur)
                    layer["b_res"] = np.zeros([1, dim_out_cur])
            self.layers[i] = layer
        return len(self.layers.keys())

    # ---------- 前向 ----------
    def fead_forward(self, datas, laynames=None):
        datas = np.asarray(datas, dtype=float)
        dim_in = self.layers[0]['w'].shape[0]
        if datas.ndim == 1:
            if dim_in == 1:
                datas = datas.reshape(-1, 1)
            elif datas.shape[0] == dim_in:
                datas = datas.reshape(1, -1)
        if datas.ndim != 2 or datas.shape[1] != dim_in:
            raise ValueError(
                f"输入 shape={datas.shape} 与第一层权重 {self.layers[0]['w'].shape} 不匹配; "
                f"期望 (N, {dim_in})")

        midValue = {}
        arr = np.sort(np.asarray(list(self.layers.keys())))
        h = datas
        for v in arr:
            layer = self.layers[v]
            inputs = h
            z = np.dot(inputs, layer["w"]) + layer["b"]
            h_act = layer['act_fun'](z)

            if layer.get("residual", False):
                if "w_res" in layer:
                    shortcut = np.dot(inputs, layer["w_res"]) + layer["b_res"]
                else:
                    shortcut = inputs
                h = h_act + shortcut
            else:
                h = h_act

            if laynames is not None:
                if laynames == 'all' or (v in laynames):
                    midValue[v] = {'netIn': inputs, 'actIn': z, 'actOut': h_act}
        return h, midValue

    # ---------- 反向 ----------
    def back_boardcast(self, datas, labs, alpha=0.01, clip=5.0):
        output, midIn = self.fead_forward(datas, laynames='all')
        labs = np.asarray(labs, dtype=float)
        if labs.ndim == 1:
            labs = labs.reshape(-1, 1)
        loss = self.lossFunc(output, labs)
        delta_h = self.deLossFunc(output, labs)          # 本层输出的梯度

        arr_desc = np.sort(np.asarray(list(self.layers.keys())))[::-1]
        delta_as, delta_hs = {}, {} # 各层
        for v in arr_desc:
            layer = self.layers[v]
            z = midIn[v]['actIn']
            a = midIn[v]['actOut']
            delta_hs[v] = delta_h                        # 存"对本层输出的梯度"，供 w_res 更新
            delta_a = delta_h * layer["de_act_fun"](z, a)
            delta_as[v] = delta_a

            delta_inputs = np.dot(delta_a, layer["w"].T)
            if layer.get("residual", False):
                if "w_res" in layer:
                    delta_inputs = delta_inputs + np.dot(delta_h, layer["w_res"].T)
                else:
                    delta_inputs = delta_inputs + delta_h
            delta_h = delta_inputs                       # 传给上一层作为其"输出梯度"

        def _clip(a): return np.clip(a, -clip, clip)
        arr_asc = np.sort(np.asarray(list(self.layers.keys())))
        for v in arr_asc:
            layer  = self.layers[v]
            inputs = midIn[v]['netIn']
            dw = _clip(np.dot(inputs.T, delta_as[v]))
            db = _clip(np.sum(delta_as[v], axis=0, keepdims=True))
            layer["w"] -= alpha * dw
            layer["b"] -= alpha * db

            if layer.get("residual", False) and "w_res" in layer:
                dw_res = _clip(np.dot(inputs.T, delta_hs[v]))
                db_res = _clip(np.sum(delta_hs[v], axis=0, keepdims=True))
                layer["w_res"] -= alpha * dw_res
                layer["b_res"] -= alpha * db_res
        return loss, output

    # ---------- 训练 ----------
    def train(self, data_train, labs_train, epoch=500, batchSize=10, alpha=0.01):
        N, dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MyNNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train

        N_batch = N // batchSize if N % batchSize == 0 else N // batchSize + 1
        loss_sum = 0
        for i in range(epoch):
            rand_index = np.random.permutation(N).tolist()
            loss_sum = 0
            for j in range(N_batch):
                index = rand_index[j * batchSize:(j + 1) * batchSize]
                loss, _ = self.back_boardcast(
                    data_train[index], lab_train_onehot[index], alpha=alpha)
                loss_sum += loss

            if i % 100 == 0:
                output, _ = self.fead_forward(datas=data_train)
                if self.tfOneHot == True:
                    y_hat = np.argmax(output, axis=1)
                    y = np.argmax(lab_train_onehot, axis=1)
                    print(f"epoch {i}: loss: {loss:.4f}, acc: {np.mean(y_hat == y):.4f}")
                else:
                    print(f"epoch {i}: loss: {loss:.4f}")
        return loss_sum

    # ---------- 评估 ----------
    def test_category_acc(self, datas, labs_true):
        output, _ = self.fead_forward(datas)      # 修复: 原版未解包
        lab_det = np.argmax(output, axis=1)
        labs_true = np.argmax(labs_true, axis=1)
        N_error = np.where(np.abs(labs_true - lab_det) > 0)[0].shape[0]
        return N_error / np.shape(datas)[0]

    # ==================== 保存 / 读取 ====================

    @staticmethod
    def _base_path(path):
        low = path.lower()
        for suf in ('.npz', '.pkl', '.py', '.json'):
            if low.endswith(suf):
                return path[:-len(suf)]
        return path

    @staticmethod
    def _ensure_dir(file_path):
        d = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(d, exist_ok=True)

    # ---------- 结构 json ----------
    def _build_structure_cfg(self):
        n = len(self.layers)
        return {
            'format_version'  : 1,
            'tfOneHot'        : bool(self.tfOneHot),
            'dim_in'          : int(self.layers[0]['w'].shape[0]),
            'list_num_hidden' : [int(self.layers[i]['w'].shape[1]) for i in range(n)],
            'list_act'        : [F.name_of(self.layers[i]['act_fun'])    for i in range(n)],
            'list_de_act'     : [F.name_of(self.layers[i]['de_act_fun']) for i in range(n)],
            'loss'            : F.name_of(self.lossFunc),
            'de_loss'         : F.name_of(self.deLossFunc),
            'list_residual'   : [bool(self.layers[i].get('residual', False)) for i in range(n)],
        }

    def save_structure(self, path):
        """保存网络结构到 <base>.json, 返回结构文件路径。"""
        base = self._base_path(path)
        struct_file = base + '.json'
        self._ensure_dir(struct_file)
        with open(struct_file, 'w', encoding='utf-8') as f:
            json.dump(self._build_structure_cfg(), f, ensure_ascii=False, indent=2)
        return struct_file

    # ---------- 参数 ----------
    def _collect_params(self):
        arrays = {}
        for i in range(len(self.layers)):
            L = self.layers[i]
            arrays[f'L{i}_w'] = L['w']
            arrays[f'L{i}_b'] = L['b']
            if 'w_res' in L:
                arrays[f'L{i}_w_res'] = L['w_res']
                arrays[f'L{i}_b_res'] = L['b_res']
        return arrays

    def save_params(self, path, fmt='npz', compress=True):
        """保存网络参数。

        参数:
            path     : 基础路径 (可带 .npz/.pkl/.py/.json 后缀, 会被去掉)
            fmt      : 'npz' | 'pkl' | 'py' | 'json'
            compress : 仅对 npz 生效
        返回: 实际写入的参数文件路径

        命名:
            npz/pkl/py -> <base>.<fmt>
            json       -> <base>_params.json  (避免与结构 <base>.json 冲突)
        """
        fmt = fmt.lower()
        if fmt not in _PARAM_FMTS:
            raise ValueError(f"fmt 只支持 {_PARAM_FMTS}, 收到: {fmt}")

        base = self._base_path(path)
        arrays = self._collect_params()

        file = base + '_params.json' if fmt == 'json' else base + '.' + fmt
        self._ensure_dir(file)

        if fmt == 'npz':
            if compress:
                np.savez_compressed(file, **arrays)
            else:
                np.savez(file, **arrays)
        elif fmt == 'pkl':
            with open(file, 'wb') as f:
                pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif fmt == 'json':
            with open(file, 'w', encoding='utf-8') as f:
                json.dump({k: v.tolist() for k, v in arrays.items()}, f)
        elif fmt == 'py':
            with open(file, 'w', encoding='utf-8') as f:
                f.write("# Auto-generated by MyNNet.save_params (fmt='py')\n")
                f.write("# 注意: py 文本格式体积大、解析慢、exec 有风险, 仅建议小模型/教学使用\n")
                f.write("PARAMS = ")
                f.write(repr({k: v.tolist() for k, v in arrays.items()}))
                f.write("\n")
        return file

    # ---------- 参数读取(按后缀分发) ----------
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
            idx = text.index('=')
            data = ast.literal_eval(text[idx + 1:].strip())
            return {k: np.asarray(v, dtype=float) for k, v in data.items()}
        else:
            raise ValueError(f"不支持的参数文件后缀: .{ext}")

    @staticmethod
    def _find_params_file(base):
        candidates = [base + '.npz', base + '.pkl', base + '.py', base + '_params.json']
        for f in candidates:
            if os.path.exists(f):
                return f
        raise FileNotFoundError(
            f"在 {base} 附近找不到参数文件, 已查找: {candidates}")

    # ---------- 整体加载 ----------
    @classmethod
    def load_model(cls, structure_path, params_path=None):
        """读取模型。
        参数:
            structure_path : 结构 json 路径 (或 base 路径, 会自动补 .json)
            params_path    : 参数文件路径; 为 None 时按
                             <base>.npz/.pkl/.py/_params.json 探测
        返回: MyNNet 实例
        """
        base = cls._base_path(structure_path)
        struct_file = base + '.json'
        with open(struct_file, 'r', encoding='utf-8') as f:
            cfg = json.load(f)

        if params_path is None:
            params_path = cls._find_params_file(base)
        arrays = cls._load_params_file(params_path)

        act_funs    = [F.get(n) for n in cfg['list_act']]
        de_act_funs = [F.get(n) for n in cfg['list_de_act']]
        lossFunc    = F.get(cfg['loss'])
        deLossFunc  = F.get(cfg['de_loss'])

        nnet = cls(
            dim_in=cfg['dim_in'],
            list_num_hidden=cfg['list_num_hidden'],
            list_act_funs=act_funs,
            list_de_act_funs=de_act_funs,
            lossFunc=lossFunc,
            deLossFunc=deLossFunc,
            tfOneHot=cfg.get('tfOneHot', False),
            list_residual=cfg.get('list_residual', None),
        )

        for i in range(len(cfg['list_num_hidden'])):
            nnet.layers[i]['w'] = np.asarray(arrays[f'L{i}_w'], dtype=float)
            nnet.layers[i]['b'] = np.asarray(arrays[f'L{i}_b'], dtype=float)
            if f'L{i}_w_res' in arrays:
                nnet.layers[i]['w_res'] = np.asarray(arrays[f'L{i}_w_res'], dtype=float)
                nnet.layers[i]['b_res'] = np.asarray(arrays[f'L{i}_b_res'], dtype=float)
        return nnet

class MySinNet():
    """使用三角函数作为激活函数, 注意原始的X和 原始的Y都是N*M的矩阵, 还需要待检验"""
    # ---------- 向后兼容别名 (保持 MyNNet.relu 等老写法可用) ----------
    sigmod       = staticmethod(F.sigmod)
    de_sigmoid   = staticmethod(F.de_sigmoid)
    mysin        = staticmethod(F.mysin)
    de_mysin     = staticmethod(F.de_mysin)
    mycos        = staticmethod(F.mycos)
    de_mycos     = staticmethod(F.de_mycos)
    sincos       = staticmethod(F.sincos)
    de_sincos    = staticmethod(F.de_sincos)
    mysqu        = staticmethod(F.mysqu)
    de_mysqu     = staticmethod(F.de_mysqu)
    relu         = staticmethod(F.relu)
    de_relu      = staticmethod(F.de_relu)
    no_active    = staticmethod(F.no_active)
    de_no_active = staticmethod(F.de_no_active)
    loss_L2      = staticmethod(F.loss_L2)
    de_loss_L2   = staticmethod(F.de_loss_L2)
    loss_CE      = staticmethod(F.loss_CE)
    de_loss_CE   = staticmethod(F.de_loss_CE)
    tfOneHot     = staticmethod(_tfOneHot)
    
    def __init__(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc,deLossFunc,
                 list_residual=None, tfOneHot=False):
        """dim_in: 原始输入数据的维度(列数); list_num_hidden: 数组,每层的维度(列数); 
        list_act_funs: 数组,每层的激活函数; list_de_act_funs: 数组,每层的激活函数返向函数; 
        lossFunc: 损失函数; deLossFunc: 损失函数的返向函数
        tfOneHot: 是否要对Y进行onehot处理; dimInFunc: 字典, 格式: {列:[函数]}, 把原始数据按函数增加多列"""
        self.layers = {}
        self.dim_in = dim_in
        self._train_cnt=0
        self.tfOneHot = tfOneHot

        if list_residual is None:
            list_residual = [False] * len(list_num_hidden)
        assert len(list_residual) == len(list_num_hidden), "list_residual 长度必须与 list_num_hidden 一致"
        self.list_residual = list(list_residual)
        self.list_num_hidden = list_num_hidden
        self.list_act_funs = list_act_funs
        self.list_de_act_funs = list_de_act_funs
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        _ = self.bulid_net(fixSeed=None)

    def test_category_acc(self,datas,labs_true):
        """测试模型精度: 正确数/总数"""
        output = self.fead_forward(datas)
        lab_det = np.argmax(output,axis=1)
        labs_true = np.argmax(labs_true,axis=1) 
        N_error = np.where(np.abs(labs_true-lab_det)>0)[0].shape[0]
    
        error_rate = N_error/np.shape(datas)[0]
        return error_rate
    def _set_param(self,layCnt,fixSeed=None): #设置指定层的w和b包括残差的w和b
        if fixSeed is not None:
            rng = np.random.default_rng(seed=fixSeed)
        if layCnt == 0:
            if self.list_residual[layCnt] == True:  #处理残差网络
                self.layers[layCnt]["residual"] = True
                if self.dim_in != self.list_num_hidden[layCnt]:
                    if fixSeed is not None:
                        self.layers[layCnt]["w_res"] = 0.01 * rng.standard_normal((self.dim_in, self.list_num_hidden[layCnt]))
                    else:
                        self.layers[layCnt]["w_res"] = 0.01 * np.random.randn(self.dim_in, self.list_num_hidden[layCnt])
                    self.layers[layCnt]["b_res"] = np.zeros([1, self.list_num_hidden[layCnt]])
            if fixSeed is not None:
                self.layers[layCnt]["w"] = 0.01 * rng.standard_normal((self.dim_in, self.list_num_hidden[layCnt]))
            else:
                self.layers[layCnt]["w"]= 0.01*np.random.randn(self.dim_in,self.list_num_hidden[layCnt])  # 用relu 激活函数 rng.uniform(size=(3, 3))
            self.layers[layCnt]["b"] = 0.1*np.ones([1,self.list_num_hidden[layCnt]])
        else:
            if self.layers[layCnt-1]['act_fun'].__name__ == 'sincos': #h是原维度的2倍
                if self.list_residual[layCnt] == True: #处理残差网络
                    self.layers[layCnt]["residual"] = True
                    if self.list_num_hidden[layCnt-1]//2 != self.list_num_hidden[layCnt]:
                        if fixSeed is not None:
                            self.layers[layCnt]["w_res"] = 0.01 * rng.standard_normal((self.list_num_hidden[layCnt-1]*2, self.list_num_hidden[layCnt]))
                        else:
                            self.layers[layCnt]["w_res"] = 0.01 * np.random.randn(self.list_num_hidden[layCnt-1]*2, self.list_num_hidden[layCnt])
                    self.layers[layCnt]["b_res"] = np.zeros([1, self.list_num_hidden[layCnt]])
                    
                if fixSeed is not None:
                    self.layers[layCnt]["w"] = 0.01 * rng.standard_normal((self.list_num_hidden[layCnt-1]*2, self.list_num_hidden[layCnt]))
                else:
                    self.layers[layCnt]["w"]= 0.01*np.random.randn(self.list_num_hidden[layCnt-1]*2,self.list_num_hidden[layCnt])
                self.layers[layCnt]["b"] = 0.1*np.ones([1,self.list_num_hidden[layCnt]])
            else:
                if self.list_residual[layCnt] == True: #处理残差网络
                    self.layers[layCnt]["residual"] = True
                    if self.list_num_hidden[layCnt-1] != self.list_num_hidden[layCnt]:
                        if fixSeed is not None:
                            self.layers[layCnt]["w_res"] = 0.01 * rng.standard_normal((self.list_num_hidden[layCnt-1]*2, self.list_num_hidden[layCnt]))
                        else:
                            self.layers[layCnt]["w_res"] = 0.01 * np.random.randn(self.list_num_hidden[layCnt-1]*2, self.list_num_hidden[layCnt])
                        self.layers[layCnt]["b_res"] = np.zeros([1, self.list_num_hidden[layCnt]])
                if fixSeed is not None:
                    self.layers[layCnt]["w"] = 0.01 * rng.standard_normal((self.list_num_hidden[layCnt-1], self.list_num_hidden[layCnt]))
                else:
                    self.layers[layCnt]["w"]= 0.01*np.random.randn(self.list_num_hidden[layCnt-1],self.list_num_hidden[layCnt])
                self.layers[layCnt]["b"] = 0.1*np.ones([1,self.list_num_hidden[layCnt]])

    def bulid_net(self,fixSeed=None):
        """构建整个网络到layers中
        dim_in: 输入数据的维度(列数); list_num_hidden: 数组,每一层的神经元个数;
        list_act_funs: 数组, 每一层的激活函数; list_de_act_funs: 数组，每一层激活函数的返向传播函数
        返回: 网络层数"""
        # 逐层的进行网络构建
        for i in range(len(self.list_num_hidden)):
            if self.layers.get(i) is None:
                self.layers[i] = {}
            self._set_param(i,fixSeed=fixSeed)
            self.layers[i]["act_fun"]= self.list_act_funs[i]
            self.layers[i]["de_act_fun"]= self.list_de_act_funs[i]
        return len(self.layers.keys())
    def fead_forward(self,datas,laynames=None):
        """前向传播, 返回最后结果和对应层的输入(是字典)
        datas:第一层的输入; laynames: 数组,需要返回输入的中间层的序号(all,表示返回所有层)"""
        
        midValue = {} #中间层的所有输入
        arr = np.sort(np.asarray(list(self.layers.keys())))
        for i,v in enumerate(arr):
            layer = self.layers[v]
            if i == 0:
                inputs = datas
                z = np.dot(inputs,layer["w"]) + layer["b"]
                h_act = layer['act_fun'](z)
                
                if layer.get("residual", False):
                    if "w_res" in layer:
                        shortcut = np.dot(inputs, layer["w_res"]) + layer["b_res"]
                    else:
                        shortcut = inputs
                    h = h_act + shortcut
                else:
                    h = h_act

            else:
                inputs = h
                z = np.dot(inputs,layer["w"])+ layer["b"]
                # h = layer['act_fun'](z)
                h_act =layer['act_fun'](z)
                if layer.get("residual", False):
                    if "w_res" in layer:
                        shortcut = np.dot(inputs, layer["w_res"]) + layer["b_res"]
                    else:
                        shortcut = inputs
                    h = h_act + shortcut
                else:
                    h = h_act
                """ 结构正向传播, 三角函数不在同时传播sin和cos, 这样非训练状态就少算很多
                if self.layers[v-1]['act_fun'].__name__ == 'mysin':
                    t = inputs.shape[1]//2
                    z = np.dot(inputs[:,:t],layer["w"])+ layer["b"]
                    h_act = layer['act_fun'](z)
                    if layer.get("residual", False):
                        if "w_res" in layer:
                            shortcut = np.dot(inputs[:,:t], layer["w_res"]) + layer["b_res"]
                        else:
                            shortcut = inputs[:,:t]
                        h = h_act + shortcut
                    else:
                        h = h_act
                elif self.layers[v-1]['act_fun'].__name__ == 'mycos':
                    t = inputs.shape[1]//2
                    z = np.dot(inputs[:,t:],layer["w"])+ layer["b"]
                    h_act =layer['act_fun'](z)
                    if layer.get("residual", False):
                        if "w_res" in layer:
                            shortcut = np.dot(inputs[:,t:], layer["w_res"]) + layer["b_res"]
                        else:
                            shortcut = inputs[:,t:]
                        h = h_act + shortcut
                    else:
                        h = h_act
                else:
                    z = np.dot(inputs,layer["w"])+ layer["b"]
                    h = layer['act_fun'](z)
                    h_act =layer['act_fun'](z)
                    if layer.get("residual", False):
                        if "w_res" in layer:
                            shortcut = np.dot(inputs, layer["w_res"]) + layer["b_res"]
                        else:
                            shortcut = inputs
                        h = h_act + shortcut
                    else:
                        h = h_act
                """
            if laynames is not None:
                if laynames == 'all' or (v in laynames):
                    midValue[v] = {'netIn':inputs,'actIn':z, 'actOut': h_act}
        return h,midValue
    def back_boardcast(self,datas,labs,alpha=0.01,clip=5.0):
        """返向传播, 计算损失, 梯度, 更新参数
        datas: 输入的x; labs: 输入的y; alpha: 更新步长系数
        返回: 上次前向传播的loss
        """
        N,D = np.shape(datas)
        # 进行前馈操作
        output,midIn = self.fead_forward(datas,laynames='all') #datas可能已经更改
        # 计算 loss
        loss = self.lossFunc(output,labs)
        #从后向前计算
        delta_h = self.deLossFunc(output,labs)
        # 从后向前计算误差

        arr_desc = np.sort(np.asarray(list(self.layers.keys())))[::-1]
        delta_as, delta_hs = {}, {} # 各层
        for i,v in enumerate(arr_desc):
            layer = self.layers[v]
            z = midIn[v]['actIn']
            a = midIn[v]['actOut']
            delta_hs[v] = delta_h
            
            delta_a = delta_h * layer["de_act_fun"](z, a)
            if self.layers[v]['act_fun'].__name__ == 'sincos':
                t = delta_a.shape[1]
                delta_a = 0.5*delta_a[:,:t//2]+0.5*delta_a[:,t//2:]
            
            delta_as[v] = delta_a
            delta_inputs = np.dot(delta_a, layer["w"].T)
            
            if layer.get("residual", False):
                if "w_res" in layer:
                    delta_inputs = delta_inputs + np.dot(delta_h, layer["w_res"].T)
                else:
                    delta_inputs = delta_inputs + delta_h
            delta_h = delta_inputs                       # 传给上一层作为其"输出梯度"
            
        def _clip(a): return np.clip(a, -clip, clip)
        
        # 利用误差 对每一层的权重进行修正
        arr_asc = np.sort(np.asarray(list(self.layers.keys())))
        for i,v in enumerate(arr_asc):
            # 计算 dw 与 db
            layer  = self.layers[v]
            inputs = midIn[v]['netIn']
            dw = _clip(np.dot(inputs.T, delta_as[v]))
            db = _clip(np.sum(delta_as[v], axis=0, keepdims=True))
            layer["w"] -= alpha * dw
            layer["b"] -= alpha * db
            
            if layer.get("residual", False) and "w_res" in layer:
                dw_res = _clip(np.dot(inputs.T, delta_hs[v]))
                db_res = _clip(np.sum(delta_hs[v], axis=0, keepdims=True))
                layer["w_res"] -= alpha * dw_res
                layer["b_res"] -= alpha * db_res
            """ 三角函数已经不再计算同时计算sin和cos了
            if v>=1 and self.layers[v-1]['act_fun'].__name__ == 'mysin':
                t = midIn[v]['netIn'].shape[1]//2
                dw = _clip(np.dot(inputs[:,:t].T, delta_as[v]))
                if layer.get("residual", False) and "w_res" in layer:
                    dw_res = _clip(np.dot(inputs[:,:t].T, delta_hs[v]))
                    db_res = _clip(np.sum(delta_hs[v], axis=0, keepdims=True))
            elif v>=1 and self.layers[v-1]['act_fun'].__name__ == 'mycos':
                t = midIn[v]['netIn'].shape[1]//2
                dw = _clip(np.dot(inputs[:,t:].T, delta_as[v]))
                if layer.get("residual", False) and "w_res" in layer:
                    dw_res = _clip(np.dot(inputs[:,t:].T, delta_hs[v]))
                    db_res = _clip(np.sum(delta_hs[v], axis=0, keepdims=True))
            else:
                dw = _clip(np.dot(inputs.T, delta_as[v]))
                if layer.get("residual", False) and "w_res" in layer:
                    layer["w_res"] -= alpha * dw_res
                    layer["b_res"] -= alpha * db_res
            """

        return loss,output
    def train(self,data_train,labs_train,epoch=500,batchSize=10,alpha=0.01,display=100):
        N,dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MySinNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train
        if data_train.ndim <= 1:
            data_train = data_train.reshape(-1,1)

        # 进行训练
        # n_epoch = 200
        # batchsize =4
        N_batch = N//batchSize if N % batchSize == 0 else N//batchSize + 1
        for i in range(epoch):
            # 数据打乱
            rand_index  = np.random.permutation(N).tolist()
            # rand_index = np.asarray(range(N) )
            # 每个batch 更新一下weight
            loss_sum =0
            for j in range(N_batch):
                index = rand_index[j*batchSize:(j+1)*batchSize]
                batch_datas = data_train[index]
                batch_labs = lab_train_onehot[index]
                loss,output = self.back_boardcast(batch_datas,batch_labs,alpha=alpha)
                loss_sum = loss_sum+loss
                
            if self.tfOneHot == True and i%display == 0:
                output,_ = self.fead_forward(datas=data_train)
                y_hat = np.argmax(output,axis=1)
                y = np.argmax(labs_train,axis=1)
                print(f"epoch {i}: loss: {loss}, accuracy: {np.sum(y_hat==y)}")
            elif i%display == 0 and self.tfOneHot == False:
                print(f"epoch {i}: loss_sum: {loss_sum};")
        return loss_sum

    # ==================== 保存 / 读取 ====================
    @staticmethod
    def _base_path(path):
        """完整文件路径的最后扩展名删除掉"""
        low = path.lower()
        for suf in ('.npz', '.pkl', '.py', '.json'):
            if low.endswith(suf):
                return path[:-len(suf)]
        return path

    @staticmethod
    def _ensure_dir(file_path):
        d = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(d, exist_ok=True)

    # ---------- 结构 json ----------
    def _build_structure_cfg(self):
        n = len(self.layers)
        return {
            'format_version'  : 1,
            'tfOneHot'        : bool(self.tfOneHot),
            'dim_in'          : int(self.layers[0]['w'].shape[0]),
            'list_num_hidden' : [int(self.layers[i]['w'].shape[1]) for i in range(n)],
            'list_act'        : [F.name_of(self.layers[i]['act_fun'])    for i in range(n)],
            'list_de_act'     : [F.name_of(self.layers[i]['de_act_fun']) for i in range(n)],
            'loss'            : F.name_of(self.lossFunc),
            'de_loss'         : F.name_of(self.deLossFunc),
            'list_residual'   : [bool(self.layers[i].get('residual', False)) for i in range(n)],
        }

    def save_structure(self, path):
        """保存网络结构到 <base>.json, 返回结构文件路径。"""
        base = self._base_path(path)
        struct_file = base + '.json'
        self._ensure_dir(struct_file)
        with open(struct_file, 'w', encoding='utf-8') as f:
            json.dump(self._build_structure_cfg(), f, ensure_ascii=False, indent=2)
        return struct_file

    # ---------- 参数 ----------
    def _collect_params(self):
        arrays = {}
        for i in range(len(self.layers)):
            L = self.layers[i]
            arrays[f'L{i}_w'] = L['w']
            arrays[f'L{i}_b'] = L['b']
            if 'w_res' in L:
                arrays[f'L{i}_w_res'] = L['w_res']
                arrays[f'L{i}_b_res'] = L['b_res']
        return arrays

    def save_params(self, path, fmt='npz', compress=True):
        """保存网络参数。

        参数:
            path     : 基础路径 (可带 .npz/.pkl/.py/.json 后缀, 会被去掉)
            fmt      : 'npz' | 'pkl' | 'py' | 'json'
            compress : 仅对 npz 生效
        返回: 实际写入的参数文件路径

        命名:
            npz/pkl/py -> <base>.<fmt>
            json       -> <base>_params.json  (避免与结构 <base>.json 冲突)
        """
        fmt = fmt.lower()
        if fmt not in _PARAM_FMTS:
            raise ValueError(f"fmt 只支持 {_PARAM_FMTS}, 收到: {fmt}")

        base = self._base_path(path)
        arrays = self._collect_params()

        file = base + '_params.json' if fmt == 'json' else base + '.' + fmt
        self._ensure_dir(file)

        if fmt == 'npz':
            if compress:
                np.savez_compressed(file, **arrays)
            else:
                np.savez(file, **arrays)
        elif fmt == 'pkl':
            with open(file, 'wb') as f:
                pickle.dump(arrays, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif fmt == 'json':
            with open(file, 'w', encoding='utf-8') as f:
                json.dump({k: v.tolist() for k, v in arrays.items()}, f)
        elif fmt == 'py':
            with open(file, 'w', encoding='utf-8') as f:
                f.write("# Auto-generated by MyNNet.save_params (fmt='py')\n")
                f.write("# 注意: py 文本格式体积大、解析慢、exec 有风险, 仅建议小模型/教学使用\n")
                f.write("PARAMS = ")
                f.write(repr({k: v.tolist() for k, v in arrays.items()}))
                f.write("\n")
        return file

    # ---------- 参数读取(按后缀分发) ----------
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
            idx = text.index('=')
            data = ast.literal_eval(text[idx + 1:].strip())
            return {k: np.asarray(v, dtype=float) for k, v in data.items()}
        else:
            raise ValueError(f"不支持的参数文件后缀: .{ext}")

    @staticmethod
    def _find_params_file(base):
        candidates = [base + '.npz', base + '.pkl', base + '.py', base + '_params.json']
        for f in candidates:
            if os.path.exists(f):
                return f
        raise FileNotFoundError(
            f"在 {base} 附近找不到参数文件, 已查找: {candidates}")

    # ---------- 整体加载 ----------
    @classmethod
    def load_model(cls, structure_path, params_path=None):
        """读取模型。
        参数:
            structure_path : 结构 json 路径 (或 base 路径, 会自动补 .json)
            params_path    : 参数文件路径; 为 None 时按
                             <base>.npz/.pkl/.py/_params.json 探测
        返回: MyNNet 实例
        """
        base = cls._base_path(structure_path)
        struct_file = base + '.json'
        with open(struct_file, 'r', encoding='utf-8') as f:
            cfg = json.load(f)

        if params_path is None:
            params_path = cls._find_params_file(base)
        arrays = cls._load_params_file(params_path)

        act_funs    = [F.get(n) for n in cfg['list_act']]
        de_act_funs = [F.get(n) for n in cfg['list_de_act']]
        lossFunc    = F.get(cfg['loss'])
        deLossFunc  = F.get(cfg['de_loss'])

        nnet = cls(
            dim_in=cfg['dim_in'],
            list_num_hidden=cfg['list_num_hidden'],
            list_act_funs=act_funs,
            list_de_act_funs=de_act_funs,
            lossFunc=lossFunc,
            deLossFunc=deLossFunc,
            tfOneHot=cfg.get('tfOneHot', False),
            list_residual=cfg.get('list_residual', None),
        )

        for i in range(len(cfg['list_num_hidden'])):
            nnet.layers[i]['w'] = np.asarray(arrays[f'L{i}_w'], dtype=float)
            nnet.layers[i]['b'] = np.asarray(arrays[f'L{i}_b'], dtype=float)
            if f'L{i}_w_res' in arrays:
                nnet.layers[i]['w_res'] = np.asarray(arrays[f'L{i}_w_res'], dtype=float)
                nnet.layers[i]['b_res'] = np.asarray(arrays[f'L{i}_b_res'], dtype=float)
        return nnet

if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt
    from typing import List, Optional
    from utils.MyTools import MyTools as mt
    from IPython import embed
    def myplot(x,*y_arrays,
                    xlabel: str = "X",
                    ylabel: str = "Y",
                    title: str = "散点图",
                    labels: Optional[List[str]] = None,
                    figsize: tuple = (8, 5),
                    grid: bool = True,
                    legend_loc: str = "best",
                    alpha: float = 0.7):
        """
        绘制单组或多组散点图，自动匹配图例

        参数:
            x: x轴数据，支持列表、numpy数组等序列类型
            *y_arrays: 可变数量的y轴数据，每传入一组就对应画一组散点
            xlabel: x轴标签名称
            ylabel: y轴标签名称
            title: 图表标题
            labels: 自定义图例名称列表，长度必须与y数组数量一致；不传则自动生成「系列1、系列2...」
            figsize: 画布尺寸 (宽, 高)
            grid: 是否显示网格线
            legend_loc: 图例位置，可选 'best','upper right','lower left' 等
            alpha: 散点透明度，0~1之间
        """
        # 校验：至少传入一组y数据
        n_series = len(y_arrays)
        if n_series == 0:
            raise ValueError("请至少传入一组 y 轴数据")

        # 校验：自定义标签数量与y数组数量匹配
        if labels is not None and len(labels) != n_series:
            raise ValueError("labels 的数量必须与 y 数组的数量一致")

        # 未传入标签时，自动生成默认标签
        if labels is None:
            labels = [f"系列 {i + 1}" for i in range(n_series)]

        # 创建画布
        plt.figure(figsize=figsize)

        # 循环绘制每一组散点
        for y, label in zip(y_arrays, labels):
            plt.scatter(x, y, label=label, alpha=alpha)

        # 图表装饰
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend(loc=legend_loc)
        if grid:
            plt.grid(alpha=0.3, linestyle="--")

        plt.tight_layout()  # 自动调整布局，避免标签截断
        plt.show()

    

    df = pd.read_pickle("D:/pyprj/cv2/NeuralNetwork/sinAngle_20261127_02.pkl")
    x_seq = pd.to_numeric(df['x'], errors='coerce').values
    y_seq = pd.to_numeric(df['angles'], errors='coerce').values
    # y_train = y_seq[x_seq<9.5] #y_seq #
    # X_train = x_seq[x_seq<9.5] #t #
    
    # 数据
    X = np.asarray(x_seq, dtype=float).reshape(-1, 1)
    y = np.asarray(y_seq, dtype=float).reshape(-1,1)

    x_mu, x_sd = X.mean(0), X.std(0) + 1e-8
    y_mu, y_sd = y.mean(),   y.std()   + 1e-8
    X = (X - x_mu) / x_sd
    y = (y - y_mu) / y_sd

    # 网络：小、浅、中间一层加残差
    nnet = MySinNet(dim_in=1,
        list_num_hidden=[8, 8, 1],
        list_act_funs=[F.mysqu, F.mysqu, F.no_active], #mysqu为什么不行
        list_de_act_funs=[F.de_mysqu, F.de_mysqu, F.de_no_active],
        lossFunc=F.loss_L2,
        deLossFunc=F.de_loss_L2,
        tfOneHot=False,
        list_residual=[False, True, False],
    )
    # _ = nnet.bulid_net(dim_in=1,
    #         list_num_hidden=[8, 8, 1],
    #         list_act_funs=[F.mycos, F.mycos, F.no_active],
    #         list_de_act_funs=[F.de_mycos, F.de_mycos, F.de_no_active],
    #         # fixSeed=42
    #     )
    nnet.train(x_seq.reshape(-1,1), y_seq.reshape(-1,1), epoch=5000, batchSize=16, alpha=1e-3)
    y_hat,midIn = nnet.fead_forward(x_seq.reshape(-1,1),laynames="all")
    # y_hat = y_hat * y_sd + y_mu
    
    fig,axs = plt.subplots(1,1)
    sca1 = axs.scatter(x=x_seq,y=y_seq,label="ori")
    sca2 = axs.scatter(x=x_seq,y=y_hat,label="pred")
    axs.legend()
    plt.show()
    embed()
    
    
    
    # nnet2 = MySinNet(dim_in=1,list_num_hidden=[8,8,1],
    #                 list_act_funs=[F.mycos,F.mycos,F.no_active],
    #                 list_de_act_funs=[F.de_mycos,F.de_mycos,F.de_no_active],lossFunc=F.loss_L2,deLossFunc=F.de_loss_L2,
    #                 tfOneHot=False)
    # nnet2.train(data_train=X.reshape(-1,1),labs_train=y.reshape(-1,1),epoch=3000,batchSize=30,alpha=0.001)
    # y_hat, _ = nnet2.fead_forward(X.reshape(-1,1))
    # y_hat = y_hat * y_sd + y_mu
    # fig,axs = plt.subplots(1,1)
    # sca1 = axs.scatter(x=x_seq,y=y_seq,label="ori")
    # sca2 = axs.scatter(x=x_seq,y=y_hat,label="pred")
    # plt.legend()
    # plt.show()
    # embed()

    
    # 下面是直接使用人眼直接判断出对应的周期T，然后直接画出T/2对应的cos函数
    y_train = y_seq[x_seq<9.5] #y_seq #
    X_train = x_seq[x_seq<9.5] #t #
    T = (X_train[-1] - X_train[0])*2
    tt = np.cos((2*np.pi/T)*(X_train - X_train[0] + 0.4378904534502466 ) ) #+ 0.4378904534502466
    arr = np.column_stack((tt,np.ones_like(tt)))
    w1,r,*_ = np.linalg.lstsq(arr,y_train)
    print(f"误差均方差: {np.mean(np.abs(y_train - arr@w1)**2 )}")

    y_hat3 = arr@w1
    fig,axs = plt.subplots(1,1)
    sca1 = axs.scatter(x=x_seq[x_seq<9.5],y=y_seq[x_seq<9.5],label="ori")
    sca2 = axs.scatter(x=x_seq[x_seq<9.5],y=y_hat3,label="pred")
    axs.legend()
    plt.show()
    # embed()
    # 保存
    # nnet.save_structure('models/mynet')              # -> models/mynet.json
    # nnet.save_params  ('models/mynet', fmt='npz')    # -> models/mynet.npz
    # nnet.save_params('models/mynet', fmt='pkl')
    # nnet.save_params('models/mynet', fmt='py')
    # nnet.save_params('models/mynet', fmt='json')   # -> models/mynet_params.json

    # 读取(自动探测参数文件)
    # nnet2 = MyNNet.load_model('models/mynet')
    # embed()
    # 读取(显式指定参数文件)
    # nnet3 = MyNNet.load_model('models/mynet.json', 'models/mynet.pkl')
    
    