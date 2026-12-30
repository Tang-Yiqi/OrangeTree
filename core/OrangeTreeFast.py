import torch
from torch import nn

from core.modules.TreeModulesFast import CTSFModules
from core.modules.SamplerFast import sampler
from core.modules.normalization import CRevIN, CLayerNorm


class OrangeTree(nn.Module):
    def __init__(self, configs):
        super().__init__()
        settings = configs['model']
        self.SamplingNum = settings['SamplingNum']
        self.dropout = settings['dropout']
        self.branches = settings['DecoderBranchNum']
        self.hidden = hidden = settings['HiddenSize']
        self.RevIN = CRevIN(configs)
        self.LayerNorm = CLayerNorm(configs)
        self.TSFModules = CTSFModules(configs)
        self.DownLinear = nn.Linear(hidden, self.branches * hidden)
        self.ResDownLinear = nn.Linear(hidden, self.branches * hidden)
        self.TSFPredictor = nn.Sequential(
            nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(hidden, 1),
        )

    def encode(self, x):
        inputs, mean, std = self.RevIN.norm(x)
        inputs = self.RevIN.affine(inputs)
        sampled = sampler(inputs, inputs.shape[1], self.SamplingNum)
        fused, shared = self.TSFModules(inputs, sampled)
        fused = torch.dropout(fused, p=self.dropout, train=self.training)
        return fused.unsqueeze(1), shared.unsqueeze(2), sampled, mean, std

    def ExpandLayer(self, layer, projection, limit):
        parents = min(layer.shape[-2], (limit + self.branches - 1) // self.branches)
        expanded = projection(layer[..., :parents, :])
        return expanded.reshape(*layer.shape[:-2], parents * self.branches, self.hidden)

    def PredictMulti(self, x, TargetLens):
        lengths = sorted(set(int(length) for length in TargetLens))
        if not lengths or lengths[0] < 1:
            raise ValueError('Expected at least one positive prediction length.')
        main, residual, sampled, mean, std = self.encode(x)
        maximum = lengths[-1]
        if self.training:
            if len(lengths) > 1:
                raise ValueError('Train one target at a time; use eval() for shared inference.')
            while main.shape[1] < maximum:
                main = self.ExpandLayer(main, self.DownLinear, maximum)
            residual = self.TSFModules.ChannelIndependentLinearEmbedding(sampled.permute(0, 2, 1)).unsqueeze(2)
            while residual.shape[2] < maximum:
                residual = self.ExpandLayer(residual, self.ResDownLinear, maximum)

        outputs = {}
        for length in lengths:
            while main.shape[1] < length:
                main = self.ExpandLayer(main, self.DownLinear, maximum)
                residual = self.ExpandLayer(residual, self.ResDownLinear, maximum)
            mixed = main[:, :length].unsqueeze(2) + residual[:, :, :length].permute(0, 2, 1, 3)
            prediction = self.TSFPredictor(mixed).squeeze(-1)
            outputs[length] = self.RevIN.UnNorm(self.RevIN.UnAffine(prediction), mean, std)
        return {int(length): outputs[int(length)] for length in TargetLens}

    def forward(self, x, TargetLen):
        return self.PredictMulti(x, [TargetLen])[int(TargetLen)]
