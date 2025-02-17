import torch
import torch.nn as nn
import numpy as np

HYAM = np.load("npy_outs/hyam.npy")
HYBM = np.load("npy_outs/hybm.npy")
def get_ps_lvl(ps):
    # Ensure hybm and hyam are torch tensors
    hybm = torch.tensor(HYBM).cuda()
    hyam = torch.tensor(HYAM).cuda()
    
    # Use unsqueeze to add an extra dimension to ps, equivalent to np.newaxis
    ps_level = ps.unsqueeze(1) * hybm.unsqueeze(0)
    ps_level += hyam.unsqueeze(0) * 100000
    
    return ps_level

def cal_qsat_water(t, p):
    # t: temperature (30, 96, 144)
    # p: pressure (30,96, 144)
    
    # Constants
    ps = torch.tensor([1013.246], device='cuda')
    ts = torch.tensor([373.16], device='cuda')
    e1 = 11.344 * (1.0 - t / ts)
    e2 = -3.49149 * (ts / t - 1.0)
    f1 = -7.90298 * (ts / t - 1.0)
    f2 = 5.02808 * torch.log10(ts / t)
    f3 = -1.3816 * (10.0 ** e1 - 1.0) / 10000000.0
    f4 = 8.1328 * (10.0 ** e2 - 1.0) / 1000.0
    f5 = torch.log10(ps)
    f = f1 + f2 + f3 + f4 + f5
    es = (10.0 ** f) * 100.0
    epsqs = torch.tensor([0.622], device='cuda')  # Assuming epsqs is a constant with a value of 0.622
    qsat_water = epsqs * es / (p - (1.0 - epsqs) * es)  # saturation w/respect to liquid only
    qsat_water = torch.where(qsat_water < 0.0, torch.tensor([1.0], device='cuda', dtype=qsat_water.dtype), qsat_water)
    return qsat_water

class RHMaskLoss(nn.Module):
    def __init__(self, inverse_y):
        super(RHMaskLoss, self).__init__()
        self.inverse_y = inverse_y

    def forward(self, x, output_type, output, target):
        ps = inverse_ps(x[:,121])
        ps_lvl = get_ps_lvl(ps)
        T = inverse_T(x[:,30:60])
        Q = inverse_q(x[:,:30])
        # add old nn pred
        #Q += get_inverse()['0_29'](x[:,122:])*30*60

        qsat_water = cal_qsat_water(T, ps_lvl)
        mask = (qsat_water == 0) * 1e-16
        qsat_water += mask
        rh_mask = (Q > qsat_water).float().cuda()
        criterion = nn.MSELoss()
        masked_base_loss = criterion(output*rh_mask, target*rh_mask)

        return masked_base_loss
