from itertools import pairwise

from torch import nn

from lab.protocol import LAYERS


def new_model():
    layers = []
    for a, b in pairwise(LAYERS):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])
