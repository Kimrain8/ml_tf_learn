# data_utils.py
import numpy as np
import pandas as pd


def tfOneHot(x):
    """将一维类别数据转换为 one-hot 编码。

    参数: x : list / tuple / 1-D numpy.ndarray / pandas.Series
    返回: np.ndarray, shape=(len(x), n_categories), dtype=int
    """
    if isinstance(x, pd.Series):
        values = x.tolist()
    elif isinstance(x, np.ndarray):
        x = x.squeeze()
        if x.ndim != 1:
            raise ValueError("x 必须是一维数组")
        values = x.tolist()
    else:
        values = list(x)

    uniValues = np.unique(values)

    i = np.where(np.isnan(uniValues))
    if len(np.array(i).ravel()) >= 1:
        raise ValueError("转onehot的数据中存在空值")
    if len(values) == 0:
        return np.asarray([])

    all_numeric = isinstance(uniValues, (np.integer, np.floating))
    if all_numeric:
        categories = sorted(uniValues)
    else:
        try:
            categories = sorted(uniValues)
        except TypeError:
            categories = sorted(uniValues, key=lambda v: str(v))

    category_to_index = {c: i for i, c in enumerate(categories)}
    out = np.zeros((len(values), len(categories)), dtype=int)
    for row, v in enumerate(values):
        out[row, category_to_index[v]] = 1
    return out