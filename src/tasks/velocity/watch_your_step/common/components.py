import torch
from torch import nn

def mlp(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes)-2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def map_encoder():
    return nn.Sequential(nn.Conv2d(3,16,3,2,1), nn.ELU(),
                         nn.Conv2d(16,32,3,2,1), nn.ELU(),
                         nn.Conv2d(32,32,3,2,1), nn.ELU(), nn.Flatten(),
                         nn.Linear(768,64), nn.ELU())


def history_encoder():
    return nn.Sequential(nn.Flatten(), mlp([225,128,64]), nn.ELU())


class FrozenETHNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        for key, value in {'_mean':torch.zeros(1,45), '_var':torch.ones(1,45),
                           '_std':torch.ones(1,45), 'count':torch.tensor(0.)}.items():
            self.register_buffer(key, value)

    def forward(self, value):
        return ((value-self._mean)/self._std.clamp_min(1e-5)).clamp(-5,5)


class CriticNormalizer(nn.Module):
    """Population moments for 45 proprio +35 privileged; binary flags stay raw."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(80))
        self.register_buffer('var', torch.ones(80))
        self.register_buffer('count', torch.tensor(0., dtype=torch.float64))
        mask = torch.ones(80, dtype=torch.bool)
        mask[48:52] = False
        self.register_buffer('continuous', mask)

    @torch.no_grad()
    def update(self, value):
        if not self.training or value.shape[0] == 0:
            return
        n = value.shape[0]
        batch_mean, batch_var = value.mean(0), value.var(0, unbiased=False)
        total = self.count + n
        delta = batch_mean-self.mean
        mean = self.mean + delta * (n/total).to(value.dtype)
        var = (self.var*self.count + batch_var*n + delta.square()*self.count*n/total)/total
        self.mean.copy_(torch.where(self.continuous, mean, 0))
        self.var.copy_(torch.where(self.continuous, var, 1))
        self.count.copy_(total)

    def forward(self, value):
        normalized = ((value-self.mean)/self.var.sqrt().clamp_min(1e-5)).clamp(-5,5)
        return torch.where(self.continuous, normalized, value)
