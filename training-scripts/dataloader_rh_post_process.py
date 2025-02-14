from torch.utils import data
import os
import numpy as np
import time
import glob
import re
import torch
import multiprocessing as mp

hyam = np.load("npy_outs/hyam.npy")
hybm = np.load("npy_outs/hybm.npy")
# norm_vec = np.load('norm_vec.npz')
# channel_max_x = norm_vec['channel_max_x']
# channel_min_x = norm_vec['channel_min_x']
# channel_max_y = norm_vec['channel_max_y']
# channel_min_y = norm_vec['channel_min_y']

# def normalization(data_x, data_y):
#     data_x_norm = (data_x - channel_min_x) / (channel_max_x - channel_min_x) * 2 - 1
#     data_y_norm = (data_y - channel_min_y) / (channel_max_y - channel_min_y) * 2 - 1
#     return data_x_norm, data_y_norm
def get_ps_from_x(x):
    ps = x[:, 121, :, :]
    ps_level = ps[:, np.newaxis, :, :] * np.array(hybm)[np.newaxis, :, np.newaxis, np.newaxis]
    ps_level += np.array(hyam)[np.newaxis, :, np.newaxis, np.newaxis] * 100000
    return ps_level

def get_ps_lvl(ps):
    #ps = x[:, 121]
    ps_level = ps[:, np.newaxis] * np.array(hybm)[np.newaxis, :]
    ps_level += np.array(hyam)[np.newaxis, :] * 100000
    return ps_level

def get_ps_level(ps):
    """
    ps: shape (96*144, 1)
    return:

    ps_level: shape (96*144, 30)
    """
    ps_level = ps[:] * np.array(hybm)[np.newaxis, :]
    ps_level += np.array(hyam)[np.newaxis, :] * 100000
    return ps_level

def cal_qsat_water(t, p):
    # t: temperature (30, 96, 144)
    # p: pressure (30,96, 144)

    # Convert input arrays to NumPy arrays and broadcast p to match t's shape
    t = np.asarray(t)
    p = np.asarray(p)
#     p = np.asarray(p)[np.newaxis, :, :]

    # Constants
    ps = 1013.246
    ts = 373.16
    e1 = 11.344 * (1.0 - t / ts)
    e2 = -3.49149 * (ts / t - 1.0)
    f1 = -7.90298 * (ts / t - 1.0)
    f2 = 5.02808 * np.log10(ts / t)
    f3 = -1.3816 * (10.0 ** e1 - 1.0) / 10000000.0
    f4 = 8.1328 * (10.0 ** e2 - 1.0) / 1000.0
    f5 = np.log10(ps)
    f = f1 + f2 + f3 + f4 + f5
    es = (10.0 ** f) * 100.0
    epsqs = 0.622  # Assuming epsqs is a constant with a value of 0.622
    qsat_water = epsqs * es / (p - (1.0 - epsqs) * es)  # saturation w/respect to liquid only
    qsat_water[qsat_water < 0.0] = 1.0
    return qsat_water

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

def inverse_61_65(y):
    y[:,0] = (y[:,0]) * (1412 - 0)
    y[:,1] = (y[:,1]) * (1412 - 0)
    y[:,2] = (y[:,2]) * (1412 - 0)
    y[:,3] = (y[:,3]) * (1412 - 0)
    y[:,4] = (y[:,4]) * (1412 - 0)
    return y

def inverse_61_64(y):
    y[:,0] = (y[:,0]+1)/2*(332+53)-53       # flns
    y[:,1] = (y[:,1]+1)/2*(419-83)+83       # flnt
    y[:,2] = (y[:,2]+1)/2*(1063+2.13)-2.13  # fsns
    y[:,3] = (y[:,3]+1)/2*(1299)+0          # fsnt
    return y

def get_inverse():
    inverse = {}
    inverse[ '0_29'] = lambda y: (y+1)/2*(3.11e-6*2)-3.11e-6
    inverse['30_59'] = lambda y: (y+1)/2*(3.63*2)-3.63
    inverse['60']    = lambda y: (y+1)/2*(2.12e-6)
    inverse['61_64'] = lambda y: inverse_61_64(y)
    inverse['61_65'] = lambda y: inverse_61_65(y)
    
    return inverse


def normalization(data_x, data_y):
    x = data_x.copy()
    y = data_y.copy()
#     print('!!!!!!!!!',x.shape,y.shape)

    x[:, 0:30,:,:]  = (x[:, 0:30,:,:] - 0) /(0.0238) * 2 - 1
    x[:,30:60,:,:]  = (x[:,30:60,:,:] - 159) / (323 - 159) * 2 - 1
    x[:,60:90,:,: ] = (x[:,60:90,:,:] + 2.13e-6) / (2.13e-6*2) * 2 - 1
    x[:,90:120,:,:] = (x[:,90:120,:,:] + 3.89e-3) / (3.89e-3*2) * 2 - 1
    x[:,120,:,:]    = (x[:,120,:,:] - 0)/ (1412 - 0)
    x[:,121,:,:]    = (x[:,121,:,:] - 59928) / (105782 - 59928)

    # output data (target)
    y[:, 0:30,:,:] = (y[:, 0:30,:,:] + 3.11e-6) / (3.11e-6*2) * 2 - 1
    y[:,30:60,:,:] = (y[:,30:60,:,:] + 3.63) / (3.63*2) * 2 - 1
    y[:,60:61,:,:]    =  y[:,60:61,:,:] / (2.12e-6) * 2 - 1

    y[:,61:62,:,:]    = (y[:,61:62,:,:] - 0) / (1412 - 0)
    y[:,62:63,:,:]    = (y[:,62:63,:,:] - 0) / (1412 - 0)
    y[:,63:64,:,:]    = (y[:,63:64,:,:] - 0) / (1412 - 0)
    y[:,64:65,:,:]    = (y[:,64:65,:,:] - 0) / (1412 - 0)
    y[:,65:66,:,:]    = (y[:,65:66,:,:] - 0) / (1412 - 0)


    data_x_norm, data_y_norm = x,y

    return data_x_norm, data_y_norm

def idx_to_filename(idx):
  return str(idx).rjust(5,'0') + '.npz'

def filename_to_idx(filename):
    data_pattern = ".*(\d{5})\.npz"
    m = re.search(data_pattern, filename)
    if m is None:
        return -1
    else:
        return int(m.group(1))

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

class RHDatasetDisk(data.Dataset):
    'Characterizes a dataset for PyTorch'
    def __init__(self, file_names, is_train, noise_std = 0, output_normalized=True, silent=False, raw_input=False):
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
            ps_lvl = get_ps_from_x(tx_raw).squeeze()
            #print(filename, " ps_lvl:", ps_lvl.shape, ps_lvl.mean())
            T = tx_raw[0,30:60]
            #print(filename, " T:", T.shape, T.mean())
            qsat_water = cal_qsat_water(T, ps_lvl)[None,:,:,:] # (1,30,96,144)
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
            qsat_water = normalize_qsat_water(qsat_water)
            qsat_water = np.transpose(qsat_water, (0,2,3,1))
            qsat_water = np.reshape(qsat_water, (-1, qsat_water.shape[-1]))
            tx = np.concatenate((tx,qsat_water), axis=1) # (N, 30+122)
            x.append(tx)
            y.append(ty)
            if self.raw_input:
                tx_raw = np.transpose(tx_raw, (0, 2, 3, 1))
                tx_raw = np.reshape(tx_raw, (-1, tx_raw.shape[-1]))
                x_raw.append(tx_raw)
            if not self.silent:
                print(index, len(self.file_names), 'x-shape & y-shape:', tx.shape, ty.shape) # (1, 96, 144, 32) (1, 96, 144, 5)
        x = np.concatenate(x, axis=0).squeeze()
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

if __name__ == '__main__':
    import os
    from offline_test_all_models_thick import load_models_single_gpu as load_models
    import json
    data_dir = "/data/nncam_data/image_set/"
    with open("json_outs/baseline.json", "r") as f:
        model_config = json.load(f)
    non_rh_model = load_models(model_config["0-29"]["ckpt_path"], None, None, None)["0_29"]

    file_names = os.listdir(data_dir)
    file_names = [data_dir + fn for fn in file_names][:10]
    mp.set_start_method("spawn")
    training_set = PostDatasetDisk(file_names, is_train=True, noise_std=0,non_rh_model=non_rh_model)
    trainloader = data.DataLoader(training_set, shuffle=False, batch_size=1, num_workers=1)
    print("hyam:", hyam.shape, hyam.mean())
    print("hybm:", hybm.shape, hybm.mean())
    for idx, batch in enumerate(trainloader):
        x, y = batch
        np.save('checkcode_x_rh'+str(idx), x.numpy())
        np.save('checkcode_y_rh'+str(idx), y.numpy())
        if idx == 5:
            break
        print(idx, x.size(), y.size())

    #training_set = Dataset(file_names, is_train=True, noise_std=0)
    #trainloader = data.DataLoader(training_set, shuffle=False, batch_size=1, num_workers=4)
    #for idx, batch in enumerate(trainloader):
    #    x, y = batch
    #    np.save('checkcode_x'+str(idx), x.numpy())
    #    np.save('checkcode_y'+str(idx), y.numpy())
    #    if idx == 2:
    #        break
    #    print(idx, x.size(), y.size())
