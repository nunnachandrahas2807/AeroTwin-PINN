import torch
import torch.nn as nn

# ==================================
# AEROTWIN PINN MODEL
# ==================================

class AeroTwinPINN(nn.Module):

    def __init__(self):

        super(AeroTwinPINN, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)

        )

    def forward(self, x):

        temperature = self.network(x)

        return temperature
