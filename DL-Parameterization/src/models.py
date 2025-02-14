import torch
import torch.nn as nn
import torch.nn.parallel
import torch.nn.functional as F
import numpy as np

print('\n************************************ using TKDE min max mean std********************************************')


def normalization(data_x, data_y):

    x = data_x
    y = data_y

    # input data (target)
    x[:, 0:30,:,:]  = (x[:, 0:30, :,:] - 0)       / (0.0238)    * 2 - 1
    x[:,30:60,:,:]  = (x[:,30:60, :,:] - 159)     / (323 - 159) * 2 - 1
    x[:,60:90,:,: ] = (x[:,60:90, :,:] + 2.13e-6) / (2.13e-6*2) * 2 - 1
    x[:,90:120,:,:] = (x[:,90:120,:,:] + 3.89e-3) / (3.89e-3*2) * 2 - 1
    x[:,120,:,:]    = (x[:,120,:,:] - 0)     / (1412 - 0)
    x[:,121,:,:]    = (x[:,121,:,:] - 59928) / (105782 - 59928) 

    # output data (target)
    y[:, 0:30,:,:] = (y[:, 0:30,:,:] + 3.11e-6) / (3.11e-6*2) * 2 - 1
    y[:,30:60,:,:] = (y[:,30:60,:,:] + 3.63)    / (3.63*2)    * 2 - 1
    y[:,60:61,:,:] =  y[:,60:61,:,:] / (2.12e-6) * 2 - 1
    
    y[:,61:62,:,:] = (y[:,61:62,:,:] - 0) / (1412 - 0)
    y[:,62:63,:,:] = (y[:,62:63,:,:] - 0) / (1412 - 0)
    y[:,63:64,:,:] = (y[:,63:64,:,:] - 0) / (1412 - 0)
    y[:,64:65,:,:] = (y[:,64:65,:,:] - 0) / (1412 - 0)
    y[:,65:66,:,:] = (y[:,65:66,:,:] - 0) / (1412 - 0)    

    data_x_norm, data_y_norm = x,y
    
    return data_x_norm, data_y_norm


# the input dimension is modified to 2 # block
class skip_layer(nn.Module):

    def __init__(self, m, activation):
        super(skip_layer, self).__init__()
        self.fc1 = nn.Linear(m, m)
        self.fc2 = nn.Linear(m, m)
        if activation=='relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation== 'tanh':
            self.activation = nn.Tanh()
        elif activation== 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError("should choose a valid activation function")

    def forward(self, x):
        s = x # 2
        y = self.fc1(x) # 3
        y = self.activation(y)
        y = self.fc2(y) # 4
        y = self.activation(y)
        y = y + s
        return y


class ResNet_output30(nn.Module):

    def __init__(self, m, activation, num_blocks, sigma=0):
        super(ResNet_output30, self).__init__()
        self.fc1 = nn.Linear(122, m)
        self.input_size = 122
        self.fc2 = nn.Linear(m, m)

        self.basicblocks = self._make_layer(m, num_blocks-1, activation)

        self.outlayer = nn.Linear(m, 30, bias=True)
        if activation=='relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation== 'tanh':
            self.activation = nn.Tanh()
        elif activation== 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError("should choose a valid activation function")

        self.node_size = m
        
        for idx, m in enumerate(self.modules()):
            if isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def _make_layer(self, m, n_layers, activation):
        layers = []
        for i in range(n_layers):
            layers.append(skip_layer(m, activation))
        return nn.Sequential(*layers)

    def forward(self, x):
        s = torch.nn.functional.pad(x,(0,self.node_size-self.input_size))
        
        y = self.fc1(x)
        y = self.activation(y)
        y = self.fc2(y)
        y = self.activation(y)
        y = y + s

        y = self.basicblocks(y)
        output = self.outlayer(y)

        return output
    
class ResNet_output5(nn.Module):

    def __init__(self, m, activation, num_blocks):
        super(ResNet_output5, self).__init__()
        self.fc1 = nn.Linear(122, m)
        self.input_size = 122
        self.fc2 = nn.Linear(m, m)
        self.basicblocks = self._make_layer(m, num_blocks-1, activation)

        self.outlayer = nn.Linear(m, 5, bias=True)
        if activation=='relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation== 'tanh':
            self.activation = nn.Tanh()
        elif activation== 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError("should choose a valid activation function")

        self.node_size = m
        # self.relu = torch.nn.Softplus()#nn.ReLU(inplace=False)

        for idx, m in enumerate(self.modules()):
            if isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def _make_layer(self, m, n_layers, activation):
        layers = []
        for i in range(n_layers):
            layers.append(skip_layer(m, activation))
        return nn.Sequential(*layers)

    def forward(self, x):

        s = torch.nn.functional.pad(x,(0,self.node_size-self.input_size))
        y = self.fc1(x)
        y = self.activation(y)
        y = self.fc2(y)
        y = self.activation(y)
        y = y + s
        y = self.basicblocks(y)
        output = self.outlayer(y)
        return output

class ResNet_output1(nn.Module):
    
    def __init__(self, m, activation, num_blocks):
        super(ResNet_output1, self).__init__()
        self.fc1 = nn.Linear(122, m)
        self.input_size = 122
        self.fc2 = nn.Linear(m, m)

        self.basicblocks = self._make_layer(m, num_blocks-1, activation)

        self.outlayer = nn.Linear(m, 1, bias=True)
        if activation=='relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation== 'tanh':
            self.activation = nn.Tanh()
        elif activation== 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError("should choose a valid activation function")

        self.node_size = m

        for idx, m in enumerate(self.modules()):
            if isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def _make_layer(self, m, n_layers, activation):
        layers = []
        for i in range(n_layers):
            layers.append(skip_layer(m, activation))
        return nn.Sequential(*layers)

    def forward(self, x):
        s = torch.nn.functional.pad(x, (0, self.node_size-self.input_size))
        y = self.fc1(x)
        y = self.activation(y)
        y = self.fc2(y)
        y = self.activation(y)
        y = y + s

        y = self.basicblocks(y)
        output = self.outlayer(y)
        return output
