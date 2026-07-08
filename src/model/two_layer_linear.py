import torch
from torch import nn


class TwoLayerLinear(nn.Module):
    def __init__(self, n_features, hidden_width, init_std=0.05):
        super().__init__()
        self.A = nn.Parameter(torch.empty(hidden_width, n_features))
        self.B = nn.Parameter(torch.empty(n_features, hidden_width))
        self.init_std = init_std
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.A, mean=0.0, std=self.init_std)
        nn.init.normal_(self.B, mean=0.0, std=self.init_std)

    def forward(self, input, **batch):
        return {"prediction": input @ self.A.T @ self.B.T}

    def product_matrix(self):
        return self.B @ self.A

    def frobenius_penalty(self):
        return torch.sum(self.A**2) + torch.sum(self.B**2)
