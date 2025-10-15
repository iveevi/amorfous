import torch
import torch.nn as nn

from collections import OrderedDict

class PowerFourierEncoder(nn.Module):
    def __init__(self, levels, dim):
        super().__init__()

        self.levels = levels
        self.output_dim = 2 * levels * dim

    def forward(self, X):
        Xs = []
        for i in range(self.levels):
            Xp = X * (2 ** i)
            Xs += [ Xp.sin(), Xp.cos() ]

        return torch.cat(Xs, dim=-1)

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, nlayers=3, nhidden=32, activation=nn.ReLU):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.nlayers = nlayers
        self.nhidden = nhidden
        
        self.layers = nn.ModuleList()
        for i in range(nlayers):
            if i == 0:
                self.layers.append(nn.Linear(input_dim, nhidden))
            else:
                self.layers.append(nn.Linear(nhidden, nhidden))
            self.layers.append(activation())

        self.output_layer = nn.Linear(nhidden, output_dim)

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return self.output_layer(X)
    
def new_model(encoder=PowerFourierEncoder(levels=8, dim=2), nhidden=32, nlayers=3):
    return nn.Sequential(OrderedDict([
        ('encoder', encoder),
        ('mlp', MLP(encoder.output_dim, 3, nlayers, nhidden))
    ]))