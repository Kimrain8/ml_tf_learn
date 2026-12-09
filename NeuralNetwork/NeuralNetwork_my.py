from sklearn.datasets import load_iris
import numpy as np
import pandas as pd
from IPython import embed
# from sklearn import datasets
iris = load_iris()

# 把手写神经网络改写成类的方式

class MySinNet():
    def __init__(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc,deLossFunc,tfOneHot=False):
        self.layers = {}
        self.tfOneHot = tfOneHot
        self.lossFunc = lossFunc
        self.deLossFunc = deLossFunc
        _ = self.bulid_net(dim_in=dim_in,list_num_hidden=list_num_hidden,list_act_funs=list_act_funs,
                           list_de_act_funs=list_de_act_funs)
    @staticmethod
    def sigmod(z):
        h = 1./(1+np.exp(-z))
        return h
    @staticmethod
    def de_sigmoid(z,h):
        return h*(1-h)
    @staticmethod
    def relu(z):
        h = np.maximum(z, 0)
        return h
    @staticmethod
    def de_relu(z,h):
        z[z <= 0] = 0
        z[z > 0] = 1.0
        return z
    @staticmethod
    def sincos(z):
        h = np.column_stack((np.sin(z),np.cos(z) ))
        return h
    @staticmethod
    def de_sincos(z,h):
        t = h.shape[-1]//2
        z = np.column_stack(( h[:,t:],-h[:,:t]))
        return z
    @staticmethod
    def no_active(z):
        h = z
        return h
    @staticmethod
    def de_no_active(z,h):
        return np.ones(h.shape)
    @staticmethod
    def loss_L2(o,lab):
        diff = lab-o
        sqrDiff = diff ** 2
        return 0.5*np.sum(sqrDiff)
    @staticmethod
    def de_loss_L2(o,lab):
        return o-lab
    @staticmethod
    def loss_CE(o,lab):    
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        loss_ce = np.sum(-lab*np.log(p))
        return loss_ce
    @staticmethod
    def de_loss_CE(o,lab):
        p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
        return p-lab
    @staticmethod
    def tfOneHot(x):
        """
        将一维类别数据转换为 one-hot 编码。
        参数: x : list / tuple / 1-D numpy.ndarray / pandas.Series
        返回: np.ndarray, shape=(len(x), n_categories), dtype=int
        """
        # 1. 统一转成一维 values
        if isinstance(x, pd.Series):
            values = x.tolist()
        elif isinstance(x, np.ndarray):
            if x.ndim != 1:
                raise ValueError("x 必须是一维数组")
            values = x.tolist()
        else:
            values = list(x)
        uniValues = np.unique(values)
        # 2. 检查空值
        # for i, v in enumerate(values):
        i = np.where(np.isnan(uniValues))
        if len(np.array(i).ravel()) >= 1:
            raise ValueError(f"转onehot的数据中存在空值")

        # 3. 输入的数据长度为0
        if len(values) == 0: return np.asarray([])

        # 4. 判断是否全部为数值型
        all_numeric = isinstance(uniValues, (np.integer, np.floating))
        # all_numeric = all(_is_numeric(v) for v in values)

        # 5. 得到排序后的唯一类别
        # uniValues = set(values)

        if all_numeric:
            # 数值型：按数值升序
            categories = sorted(uniValues)
        else:
            # 非数值型：按字典序；若混合类型不可比较，用 str 兜底
            try:
                categories = sorted(uniValues)
            except TypeError:
                categories = sorted(uniValues, key=lambda v: str(v))

        # 6. 建立类别到列索引的映射
        category_to_index = {c: i for i, c in enumerate(categories)}

        # 7. 生成 one-hot 矩阵
        out = np.zeros((len(values), len(categories)), dtype=int)
        for row, v in enumerate(values):
            out[row, category_to_index[v]] = 1
        return out
    def test_category_acc(self,datas,labs_true):
        output = self.fead_forward(datas)
        lab_det = np.argmax(output,axis=1)
        labs_true = np.argmax(labs_true,axis=1) 
        N_error = np.where(np.abs(labs_true-lab_det)>0)[0].shape[0]
    
        error_rate = N_error/np.shape(datas)[0]
        return error_rate
    def bulid_net(self,dim_in,list_num_hidden,list_act_funs,list_de_act_funs):
        """构建整个网络到layers中
        dim_in: 输入数据的维度(列数); list_num_hidden: 数组,每一层的神经元个数;
        list_act_funs: 数组, 每一层的激活函数; list_de_act_funs: 数组，每一层激活函数的返向传播函数
        返回: 网络层数"""
        # 逐层的进行网络构建
        for i in range(len(list_num_hidden)):
            layer = {}
            # 定义每一层的权重
            if i ==0:
                # layer["w"]= 0.2*np.random.randn(dim_in,list_num_hidden[i])-0.1 # 用sigmoid激活函数
                layer["w"]= 0.01*np.random.randn(dim_in,list_num_hidden[i])  # 用relu 激活函数
            else:
                # layer["w"]= 0.2*np.random.randn(list_num_hidden[i-1],list_num_hidden[i])-0.1 # 用sigmoid激活函数
                if self.layers[i-1]['act_fun'].__name__ == 'sincos':
                    layer["w"]= 0.01*np.random.randn(list_num_hidden[i-1]*2,list_num_hidden[i]) 
                else:
                    layer["w"]= 0.01*np.random.randn(list_num_hidden[i-1],list_num_hidden[i]) # 用relu 激活函数
            
            # 定义每一层的偏置
            layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
            layer["act_fun"]= list_act_funs[i]
            layer["de_act_fun"]= list_de_act_funs[i]
            # layers.append(layer)
            self.layers[i] = layer
        return len(self.layers.keys())
    def fead_forward(self,datas,laynames=None):
        """前向传播, 返回最后结果和对应层的输入
        datas:第一层的输入; laynames: 需要返回输入的中间层(all,表示返回所有层)"""
        # input_layers = []
        # input_acfun = []
        midValue = {} #中间层的所有输入。
        
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)
        for i,v in enumerate(arr):
            layer = self.layers[v]
            if i == 0:
                inputs = datas
                z = np.dot(inputs,layer["w"]) + layer["b"]
                h = layer['act_fun'](z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
            else:
                inputs = h
                z = np.dot(inputs,layer["w"])+ layer["b"]
                h = layer['act_fun'](z)
                if laynames is not None:
                    if laynames == 'all' or (v in laynames):
                        midValue[v] = {'netIn':inputs,'actIn':z}
        return h,midValue
    def back_boardcast(self,datas,labs,alpha=0.01):
        """返向传播, 计算损失, 梯度, 更新参数
        datas: 输入的x; labs: 输入的y; alpha: 更新步长系数
        返回: 上次前向传播的loss
        """
        N,D = np.shape(datas)
        # 进行前馈操作
        output,midIn = self.fead_forward(datas,laynames='all')
        # 计算 loss
        loss = self.lossFunc(output,labs)
        #从后向前计算
        deltas0 = self.deLossFunc(output,labs)
        # 从后向前计算误差
        deltas =[]
        arr = np.asarray(list(self.layers.keys()))
        arr = np.sort(arr)[::-1]
        for i,v in enumerate(arr):
            if i ==0:
                h = output
                z = midIn[v]['actIn']  
                delta = deltas0*self.layers[v]["de_act_fun"](z,h)
            else:
                h = midIn[v+1]['netIn']
                z = midIn[v]['actIn']  
                # print(layers[index]["de_act_fun"](z,h)[1])
                delta = np.dot(delta,self.layers[v+1]["w"].T)*self.layers[v]["de_act_fun"](z,h)
                if self.layers[v]['act_fun'].__name__ == 'sincos':
                    t = delta.shape[1]
                    delta = 0.5*delta[:,:t//2]+0.5*delta[:,t//2:]
                    
            deltas.insert(0,delta)
        
        # 利用误差 对每一层的权重进行修成
        arr = np.asarray(list(self.layers.keys()))
        for i,v in enumerate(arr):
            # 计算 dw 与 db
            dw = np.dot(midIn[v]['netIn'].T,deltas[v])
            db = np.sum(deltas[v],axis=0,keepdims=True)
            # 梯度下降
            self.layers[v]["w"] = self.layers[v]["w"] - alpha*dw
            self.layers[v]["b"] = self.layers[v]["b"] - alpha*db
        return loss,output
    def train(self,data_train,labs_train,epoch=500,batchSize=10):
        N,dim_in = np.shape(data_train)
        if self.tfOneHot == True and labs_train.ndim <= 1:
            lab_train_onehot = MySinNet.tfOneHot(labs_train)
        else:
            lab_train_onehot = labs_train
        # 准备 bulid_net
        # list_num_hidden=[4,4,3]
        # list_act_funs = [relu,relu,no_active] #[relu,relu,relu,relu,no_active]   #[relu,relu,no_active]  sigmod
        # list_de_act_funs= [de_relu,de_relu,de_no_active] #[de_relu,de_relu,de_relu,de_relu,de_no_active]    #[de_relu,de_relu,de_no_active] de_sigmoid
        
        # 定义损失函数
        # loss_fun = MySinNet.loss_L2 #loss_CE
        # de_loss_fun = MySinNet.de_loss_L2 #de_loss_CE
        # _ = self.bulid_net(dim_in,list_num_hidden,list_act_funs,list_de_act_funs,lossFunc=loss_fun,deLossFunc=de_loss_fun)
        
        
        # 进行训练
        # n_epoch = 200
        # batchsize =4
        N_batch = N//batchSize
        for i in range(epoch):
            # 数据打乱
            rand_index  = np.random.permutation(N).tolist()
            # 每个batch 更新一下weight
            loss_sum =0
            for j in range(N_batch):
                index = rand_index[j*batchSize:(j+1)*batchSize]
                batch_datas = data_train[index]
                batch_labs = lab_train_onehot[index]
                loss,output = self.back_boardcast(batch_datas,batch_labs,alpha=0.01)
                loss_sum = loss_sum+loss
                
            if self.tfOneHot == True and i%100 == 0:
                output,_ = self.fead_forward(datas=data_train)
                y_hat = np.argmax(output,axis=1)
                y = np.argmax(labs_train,axis=1)
                print(f"epoch {i}: loss: {loss}, accuracy: {np.sum(y_hat==y)}")
            elif i%100 == 0 and self.tfOneHot == False:
                print(f"epoch {i}: loss: {loss}")
        return loss_sum


def sigmod(z):
    h = 1./(1+np.exp(-z))
    return h
def de_sigmoid(z,h):
    return h*(1-h)
    
def relu(z):
    h = np.maximum(z, 0)
    return h
def de_relu(z,h):
    z[z <= 0] = 0
    z[z > 0] = 1.0
    return z

def no_active(z):
    h = z
    return h
def de_no_active(z,h):
    return np.ones(h.shape)
  
def loss_L2(o,lab):
    diff = lab-o
    sqrDiff = diff ** 2
    return 0.5*np.sum(sqrDiff)
def de_loss_L2(o,lab):
    return o-lab


def loss_CE(o,lab):    
    p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
    loss_ce = np.sum(-lab*np.log(p))
    return loss_ce
def de_loss_CE(o,lab):
    p = np.exp(o)/np.sum(np.exp(o),axis=1,keepdims=True)
    return p-lab

def bulid_net(dim_in,list_num_hidden,list_act_funs,list_de_act_funs):
    layers=[]
    
    # 逐层的进行网络构建
    for i in range(len(list_num_hidden)):
        layer = {}
        
        # 定义每一层的权重
        if i ==0:
            # layer["w"]= 0.2*np.random.randn(dim_in,list_num_hidden[i])-0.1 # 用sigmoid激活函数
            layer["w"]= 0.01*np.random.randn(dim_in,list_num_hidden[i])  # 用relu 激活函数
        else:
            # layer["w"]= 0.2*np.random.randn(list_num_hidden[i-1],list_num_hidden[i])-0.1 # 用sigmoid激活函数
            layer["w"]= 0.01*np.random.randn(list_num_hidden[i-1],list_num_hidden[i]) # 用relu 激活函数
        
        # 定义每一层的偏置
        layer["b"] = 0.1*np.ones([1,list_num_hidden[i]])
        layer["act_fun"]= list_act_funs[i]
        layer["de_act_fun"]= list_de_act_funs[i]
        layers.append(layer)
        
    return layers

def fead_forward(datas,layers):
    input_layers = []
    input_acfun = []
    for i in range(len(layers)):
        layer = layers[i]
        if i ==0:
            inputs = datas
            z = np.dot(inputs,layer["w"]) + layer["b"]
            h = layer['act_fun'](z)
            input_layers.append(inputs)
            input_acfun.append(z)
        else:
            inputs = h
            z = np.dot(inputs,layer["w"])+ layer["b"]
            h = layer['act_fun'](z)
            input_layers.append(inputs)
            input_acfun.append(z)
    return input_layers,input_acfun,h

# 进行参数更新    
def updata_wb(datas,labs,layers, loss_fun,de_loss_fun,alpha=0.01):
    N,D = np.shape(datas)
    # 进行前馈操作
    inputs,input_acfun,output = fead_forward(datas,layers)
    # 计算 loss
    loss = loss_fun(output,labs)
    #从后向前计算
    deltas0 = de_loss_fun(output,labs)
    # 从后向前计算误差
    deltas =[]
    for i in range(len(layers)):
        index = -i-1
        if i ==0:
            h = output
            z = input_acfun[index]
            delta = deltas0*layers[index]["de_act_fun"](z,h)
        else:
            h = inputs[index+1]
            z = input_acfun[index]
            # print(layers[index]["de_act_fun"](z,h)[1])
            delta = np.dot(delta,layers[index+1]["w"].T)*layers[index]["de_act_fun"](z,h)
        
        deltas.insert(0,delta)
    
    # 利用误差 对每一层的权重进行修成
    for i in range(len(layers)):
        # 计算 dw 与 db
        dw = np.dot(inputs[i].T,deltas[i])
        db = np.sum(deltas[i],axis=0,keepdims=True)
        # 梯度下降
        layers[i]["w"] = layers[i]["w"] - alpha*dw
        layers[i]["b"] = layers[i]["b"] - alpha*db
        
    return layers,loss

def test_accuracy(datas,labs_true,layers):
    _,_,output = fead_forward(datas,layers)
    lab_det = np.argmax(output,axis=1)
    labs_true = np.argmax(labs_true,axis=1) 
    N_error = np.where(np.abs(labs_true-lab_det)>0)[0].shape[0]
   
    error_rate = N_error/np.shape(datas)[0]
    return error_rate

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

def load_dataset_iris_my(file_data,N_train):
    # 数据读取
    # datas = np.loadtxt(file_data,dtype = np.float64, delimiter = ',',usecols=(0,1,2,3))
    # labs = np.loadtxt(file_data,dtype = str, delimiter = ',',usecols=(4))
    # print(labs.shape)
    
    t1 = 2*np.random.random(80) - 1
    t2 = 2*np.random.random(80) - 1
    x = np.column_stack((t1.reshape(-1,1),t2.reshape(-1,1)))
    y = np.zeros((80,1))
    
    t1 = np.linspace(0,2*np.pi,num=80) + np.random.random(80)/2
    t2 = 2*np.sin(t1)
    t3 = 2*np.cos(t1)
    t3 = t3 + np.random.random(80)/2
    x1 = np.hstack((t2.reshape(-1,1),t3.reshape(-1,1)))
    y1 = np.ones((80,1))

    datas = np.vstack((x,x1))
    labs = np.vstack((y,y1)).ravel()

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


if __name__=="__main__":
    file_data = "D:/pyprj/cv2/mydata/iris.data"
    # iris = datasets.load_iris()
    # iris_data = np.hstack((iris.data,iris.target.reshape(-1,1)))
    
    # data_train,lab_train_onehot,data_test,lab_test_onehot,dic_index2str =load_dataset_iris_my(file_data,100)
    data_train,lab_train_onehot,data_test,lab_test_onehot,dic_index2str =load_dataset_iris(file_data,100)

    N,dim_in = np.shape(data_train)
    
    # 定义网络结构
    list_num_hidden=[8,16,3]
    list_act_funs = [MySinNet.relu,MySinNet.sincos,MySinNet.no_active] #[relu,relu,relu,relu,no_active]   #[relu,relu,no_active]  sigmod
    list_de_act_funs= [MySinNet.de_relu,MySinNet.de_sincos,MySinNet.de_no_active] #[de_relu,de_relu,de_relu,de_relu,de_no_active]    #[de_relu,de_relu,de_no_active] de_sigmoid
    
    model = MySinNet(dim_in=dim_in,list_num_hidden=list_num_hidden,list_act_funs=list_act_funs,
                    list_de_act_funs=list_de_act_funs,lossFunc=MySinNet.loss_L2,deLossFunc=MySinNet.de_loss_L2,tfOneHot=True)
    # _ = model.train(data_train=data_train,labs_train=lab_train_onehot)
    embed()
    
    # 定义损失函数
    # loss_fun = loss_CE
    # de_loss_fun=de_loss_CE
    
    # loss_fun = loss_L2
    # de_loss_fun=de_loss_L2
    
    # layers = bulid_net(dim_in,list_num_hidden,list_act_funs,list_de_act_funs)
    
   
    # # 进行训练
    # n_epoch = 200
    # batchsize =4
    # N_batch = N//batchsize
    # for i in range(n_epoch):
    #     # 数据打乱
    #     rand_index  = np.random.permutation(N).tolist()
    #     # 每个batch 更新一下weight
    #     loss_sum =0
    #     for j in range(N_batch):
    #         index = rand_index[j*batchsize:(j+1)*batchsize]
    #         batch_datas = data_train[index]
    #         batch_labs = lab_train_onehot[index]
    #         layers,loss = updata_wb(batch_datas,batch_labs,layers,loss_fun,de_loss_fun,alpha=0.01)
    #         loss_sum = loss_sum+loss
            
    #     error = test_accuracy(data_train,lab_train_onehot,layers)
    #     print("epoch %d  error  %.2f%%  loss_all %.2f"%(i,error*100,loss_sum))
    
    # #进行测试
    # error = test_accuracy(data_test,lab_test_onehot,layers)
    # print(error)
    
    
