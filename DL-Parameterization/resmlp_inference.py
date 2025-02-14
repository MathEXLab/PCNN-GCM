import os
import time
import sys 
import random
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = '0, 1, 2'
sys.path.append("./src/") 
import models

def inverse_61_65(x):
    x[:,0] = (x[:,0]) * (1412 - 0)
    x[:,1] = (x[:,1]) * (1412 - 0)
    x[:,2] = (x[:,2]) * (1412 - 0)
    x[:,3] = (x[:,3]) * (1412 - 0)
    x[:,4] = (x[:,4]) * (1412 - 0)
    return x

inverse = {}
inverse['0_29']  = lambda x: (x+1)/2*(3.11e-6*2)-3.11e-6
inverse['30_59'] = lambda x: (x+1)/2*(3.63*2)-3.63
# inverse['60']    = lambda x: (x+1)/2*(2.12e-6)
# inverse['61_64'] = lambda x: inverse_61_64(x)
inverse['61_65'] = lambda x: inverse_61_65(x)

# inverse = {}
# inverse['0_29'] = lambda x: (x+1)/2*(3.11e-6*2)-3.11e-6
# inverse['30_59'] = lambda x: (x+1)/2*(3.63*2)-3.63
# inverse['61_65'] = lambda x: inverse_61_65(x)

def sync_flag(file):
    
    while 1:
        if os.path.exists(file):
            return os.path.exists(file)
            # break
        else:
            continue


import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim

# load model
all_models = {}

network_summary = {}
network_summary['resnet'] = {}
network_summary['resnet']['0-29'] = 'resnet_output30'
network_summary['resnet']['30-59'] = 'resnet_output30'
network_summary['resnet']['61-65'] = 'resnet_output5'

# hyperparameters (fixed)
num_blocks = 7
node_size  = 512
activation = 'relu'
dropout    = 0
network    = 'resnet'

for output_type in ['0-29', '30-59', '61-65']:
    
    if network_summary[network][output_type] == 'resnet_output30':
        model = models.ResNet_output30(node_size, activation, num_blocks)
    elif network_summary[network][output_type] == 'resnet_output1':
        model = models.ResNet_output1(node_size, activation, num_blocks)
    elif network_summary[network][output_type] == 'resnet_output5':
        model = models.ResNet_output5(node_size, activation, num_blocks)
    else:
        model = None
    
    model = torch.nn.DataParallel(model).cuda()

    print('------------------------output type: {}-----------------------'.format(output_type))
    print('Total number of params: {}'.format(sum(p.numel() for p in model.parameters())))  
 
    if output_type == '61-65':
        resume = 'ckpts/61-65/checkpoint.pth.tar'
    if output_type == '0-29':
        resume = 'ckpts/0-29/checkpoint.pth.tar'
    if output_type == '30-59':
        resume = 'ckpts/30-59/checkpoint.pth.tar'

    print('loading the checkpoint: {}'.format(resume))

    checkpoint = torch.load(resume)['state_dict']

    model.load_state_dict(checkpoint)
    all_models[output_type]= model


step = 0

while 1:

    # check if cam has gen the data_buffer.bin
    print("\n\033[1;35mWaiting for Fortran2Python...\033[0m\n")

    buffer_flag_1 = sync_flag("../data_interface/buffer_flag_1.log")
    if buffer_flag_1 == 1:
        print("Fortran2Python start...")
        os.remove("../data_interface/buffer_flag_1.log")
        buffer_flag_1 = False

    # init data_x
    print("Data initialization...")
    time_start = time.time()

    solin = np.fromfile("../data_interface/solin.bin", dtype='>f8') 
    solin = solin.astype(np.float64)
    solin = solin.reshape(96,144).T

    ps = np.fromfile("../data_interface/ps.bin", dtype='>f8') 
    ps = ps.astype(np.float64)
    ps = ps.reshape(96,144).T

    Q = np.fromfile("../data_interface/Q.bin", dtype='>f8') 
    Q = Q.astype(np.float64)
    Q = Q.reshape(30,96,144).transpose((2,1,0))

    T = np.fromfile("../data_interface/T.bin", dtype='>f8') 
    T = T.astype(np.float64)
    T = T.reshape(30,96,144).transpose((2,1,0))

    dqvls = np.fromfile("../data_interface/dqvls.bin", dtype='>f8') 
    dqvls = dqvls.astype(np.float64)
    dqvls = dqvls.reshape(30,96,144).transpose((2,1,0))

    dTls = np.fromfile("../data_interface/dTls.bin", dtype='>f8') 
    dTls = dTls.astype(np.float64)
    dTls = dTls.reshape(30,96,144).transpose((2,1,0))

    Q = Q.reshape(144*96,30)
    T = T.reshape(144*96,30)
    dqvls = dqvls.reshape(144*96,30)
    dTls  = dTls.reshape(144*96,30)
    solin = solin.reshape(144*96,1)
    ps = ps.reshape(144*96,1)

    # input and extend input    
    data_x  = np.concatenate((Q, T, dqvls, dTls, solin, ps), axis = 1)

    print('Initialization, using time: {} sec\n'.format(time.time() - time_start))


    # input data normalization
    print("Data Preprocessing...")
    time_start = time.time()

    data_x[:,  0:30 ] = (data_x[:, 0:30 ] - 0)       / (0.0238)    * 2 - 1
    data_x[:, 30:60 ] = (data_x[:,30:60 ] - 159)     / (323 - 159) * 2 - 1
    data_x[:, 60:90 ] = (data_x[:,60:90 ] + 2.13e-6) / (2.13e-6*2) * 2 - 1
    data_x[:, 90:120] = (data_x[:,90:120] + 3.89e-3) / (3.89e-3*2) * 2 - 1
    data_x[:, 120] = (data_x[:,120] - 0)     / (1412 - 0)
    data_x[:, 121] = (data_x[:,121] - 59928) / (105782 - 59928)

    points_x = torch.cuda.FloatTensor(data_x)

    print('Data Preprocessing, using time: {} sec\n'.format(time.time() - time_start))


    # Inference
    print("Inferencing...")
    time_start = time.time()

    with torch.no_grad():
        y_1 = inverse['0_29'](all_models['0-29'](points_x).detach().cpu().numpy())
        y_2 = inverse['30_59'](all_models['30-59'](points_x).detach().cpu().numpy())
        y_3 = inverse['61_65'](all_models['61-65'](points_x).detach().cpu().numpy())

    print('Inference finished, using time: {} sec\n'.format(time.time() - time_start))

    # write back to bin file
    print("Writing back to data_buffer...")
    time_start = time.time()

    qtend = y_1.reshape(144,96,30).transpose((2,1,0)).astype('>f8')
    stend = y_2.reshape(144,96,30).transpose((2,1,0)).astype('>f8')

    soll  = y_3[:, 0].reshape(144,96).T.astype('>f8')
    sols  = y_3[:, 1].reshape(144,96).T.astype('>f8')
    solsd = y_3[:, 2].reshape(144,96).T.astype('>f8')
    solld = y_3[:, 3].reshape(144,96).T.astype('>f8')
    fsds  = y_3[:, 4].reshape(144,96).T.astype('>f8')

    soll[soll<0]   = 0.0
    sols[sols<0]   = 0.0
    solsd[solsd<0] = 0.0
    solld[solld<0] = 0.0
    fsds[fsds<0]   = 0.0

    flns  = y_3[:,0].reshape(144,96).T.astype('>f8')
    flnt  = y_3[:,1].reshape(144,96).T.astype('>f8')
    fsns  = y_3[:,2].reshape(144,96).T.astype('>f8')
    fsnt  = y_3[:,3].reshape(144,96).T.astype('>f8')

    qtend.tofile("../data_interface/qtend.bin")
    stend.tofile("../data_interface/stend.bin")

    soll.tofile("../data_interface/soll.bin")
    sols.tofile("../data_interface/sols.bin")
    solsd.tofile("../data_interface/solsd.bin")
    solld.tofile("../data_interface/solld.bin")
    fsds.tofile("../data_interface/fsds.bin")

    flns.tofile("../data_interface/flns.bin")
    flnt.tofile("../data_interface/flnt.bin")
    fsns.tofile("../data_interface/fsns.bin")
    fsnt.tofile("../data_interface/fsnt.bin")

    print('Writing back finished, using time: {} sec\n'.format(time.time() - time_start))

    step = step + 1
    print("Step", step, "integration\n")

    file = open('../data_interface/buffer_flag_2.log','w')
    file.close()
