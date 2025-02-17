import torch
from torch.utils import data
import numpy as np
import os

class PostDatasetDisk(data.Dataset):
    'Characterizes a dataset for PyTorch'
    def __init__(self, file_names, is_train, noise_std = 0, output_normalized=True, silent=False, raw_input=False, non_rh_model=None):
        ### load the data ###
        all_files = file_names
        for i in range(17507,17530):
            for file_name in all_files:
                if str(i) in file_name:
                    all_files.remove(file_name)
        for i in ['00001', '08690', '17522', '26210']:
            for file_name in all_files:
                if i in file_name:
                    all_files.remove(file_name)
        self.silent = silent
        self.file_names = all_files
        self.noise_std = noise_std
        self.is_train = is_train
        self.size = len(self.file_names)
        self.output_normalized = output_normalized
        self.raw_input = raw_input
        self.non_rh_model = non_rh_model

    def __len__(self):
        'Denotes the total number of samples'
        return self.size

    def __getitem__(self, index):
        'Generates one sample of data'
        x = []
        y = []
        x_raw = []
        filename = self.file_names[index]
        #for idx, file_name in enumerate(file_names):
        if os.path.exists(filename):
            #print(filename)
            _file = np.load(filename)
            tx_raw = _file["data_x"]
            ty = _file["data_y"]
            #ps_lvl = get_ps_from_x(tx_raw).squeeze()
            #print(filename, " ps_lvl:", ps_lvl.shape, ps_lvl.mean())
            #T = tx_raw[0,30:60]
            #print(filename, " T:", T.shape, T.mean())
            #qsat_water = cal_qsat_water(T, ps_lvl)[None,:,:,:] # (1,30,96,144)
            #print(filename, " qsat:", qsat_water.shape, qsat_water.mean())
            #qsat_water = np.zeros((1,30,96,144))
            #print(filename, " normalize qsat:", normalize_qsat_water(qsat_water))
            ############# normalization ###############
            #tx, ty = normalization(tx_raw, ty)
            tx = normalize_x(tx_raw)   
            if self.output_normalized: 
                ty = normalize_y(ty)   
            tx = np.transpose(tx, (0, 2, 3, 1))
            ty = np.transpose(ty, (0, 2, 3, 1))
            tx = np.reshape(tx, (-1, tx.shape[-1]))
            ty = np.reshape(ty, (-1, ty.shape[-1]))
            #qsat_water = normalize_qsat_water(qsat_water)
            #qsat_water = np.transpose(qsat_water, (0,2,3,1))
            #qsat_water = np.reshape(qsat_water, (-1, qsat_water.shape[-1]))
            #tx = np.concatenate((tx,qsat_water), axis=1) # (N, 30+122)
            x.append(tx)
            y.append(ty)
            if self.raw_input:
                tx_raw = np.transpose(tx_raw, (0, 2, 3, 1))
                tx_raw = np.reshape(tx_raw, (-1, tx_raw.shape[-1]))
                x_raw.append(tx_raw)
            if not self.silent:
                print(index, len(self.file_names), 'x-shape & y-shape:', tx.shape, ty.shape) # (1, 96, 144, 32) (1, 96, 144, 5)
        x = np.concatenate(x, axis=0).squeeze()
        input_tensor = torch.from_numpy(x).to('cuda')
        pred = self.non_rh_model(input_tensor).cpu().detach().numpy()
        x = np.concatenate((x, pred), axis=1)
        y = np.concatenate(y, axis=0).squeeze()
        if self.raw_input:
            x_raw = np.concatenate(x_raw, axis=0).squeeze()

        if self.is_train and self.noise_std>0:
            # print(self.noise_std)
            noise_x = np.random.randn(x.shape[0]) * self.noise_std
            noise_y = np.random.randn(y.shape[0]) * self.noise_std
            x = x + noise_x
            y = y + noise_y

        if self.raw_input:
            return x, y, x_raw
        return x, y

class Dataset(data.Dataset):
    'Characterizes a dataset for PyTorch'
    def __init__(self, file_names, is_train, noise_std = 0):
        ### load the data ###
        x = []
        y = []
        file_names.sort(key=filename_to_idx)
        for idx, file_name in enumerate(file_names):
            _file = np.load(file_name)
            tx = _file["data_x"]
            ty = _file["data_y"]
            ############# normalization ###############
            tx, ty = normalization(tx, ty)
            tx = np.transpose(tx, (0, 2, 3, 1))
            ty = np.transpose(ty, (0, 2, 3, 1))
            tx = np.reshape(tx, (-1, tx.shape[-1]))
            ty = np.reshape(ty, (-1, ty.shape[-1]))
            x.append(tx)
            y.append(ty)
            if not self.silent:
                print(idx, len(file_names), 'x-shape & y-shape:', tx.shape, ty.shape) # (1, 96, 144, 32) (1, 96, 144, 5)
        self.x = np.concatenate(x, axis=0)
        self.y = np.concatenate(y, axis=0)
#         print('size of self.x!!!!!!!!!!!!!',np.shape(self.x))
        self.size = self.x.shape[0]
        print(self.x.shape, self.y.shape, self.size)
        self.noise_std = noise_std
        self.is_train = is_train

    def __len__(self):
        'Denotes the total number of samples'
        return self.size

    def __getitem__(self, index):
        'Generates one sample of data'
        x = self.x[index:index+1]
        y = self.y[index:index+1]

        x = x[0]
        y = y[0]

        if self.is_train and self.noise_std>0:
            # print(self.noise_std)
            noise_x = np.random.randn(x.shape[0]) * self.noise_std
            noise_y = np.random.randn(y.shape[0]) * self.noise_std
            x = x + noise_x
            y = y + noise_y

        return x, y

def normalize_qsat_water(q_sat):
    x = q_sat.copy()
    x  = (x - 0) /(0.0238) * 2 - 1
    return x

def inverse_q(q):
    x = q
    return (x + 1) / 2 * (0.0238)

def inverse_qsat_water(q_sat):
    x = q_sat
    return (x + 1) / 2 * (0.0238)

def inverse_T(t):
    return (t + 1) / 2 * (323 - 159) + 159

def inverse_ps(ps):
    return ps * (105782 - 59928) + 59928

def normalize_x(data_x):
    x = data_x.copy()

    x[:, 0:30,:,:]  = (x[:, 0:30,:,:] - 0) /(0.0238) * 2 - 1
    x[:,30:60,:,:]  = (x[:,30:60,:,:] - 159) / (323 - 159) * 2 - 1
    x[:,60:90,:,: ] = (x[:,60:90,:,:] + 2.13e-6) / (2.13e-6*2) * 2 - 1
    x[:,90:120,:,:] = (x[:,90:120,:,:] + 3.89e-3) / (3.89e-3*2) * 2 - 1
    x[:,120,:,:]    = (x[:,120,:,:] - 0)/ (1412 - 0)
    x[:,121,:,:]    = (x[:,121,:,:] - 59928) / (105782 - 59928)

    data_x_norm = x

    return data_x_norm

def normalize_y(data_y):
    y = data_y.copy()
    # output data (target)
    y[:, 0:30,:,:] = (y[:, 0:30,:,:] + 3.11e-6) / (3.11e-6*2) * 2 - 1
    y[:,30:60,:,:] = (y[:,30:60,:,:] + 3.63) / (3.63*2) * 2 - 1
    y[:,60:61,:,:]    =  y[:,60:61,:,:] / (2.12e-6) * 2 - 1

    y[:,61:62,:,:]    = (y[:,61:62,:,:] - 0) / (1412 - 0)
    y[:,62:63,:,:]    = (y[:,62:63,:,:] - 0) / (1412 - 0)
    y[:,63:64,:,:]    = (y[:,63:64,:,:] - 0) / (1412 - 0)
    y[:,64:65,:,:]    = (y[:,64:65,:,:] - 0) / (1412 - 0)
    y[:,65:66,:,:]    = (y[:,65:66,:,:] - 0) / (1412 - 0)

    data_y_norm = y

    return data_y_norm

