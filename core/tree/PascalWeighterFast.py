import torch
import torch.nn.functional as F


class CPascalWeighter:
    def __init__(self, HiddenSize, WeighterHiddenSize):
        self.HiddenSize = HiddenSize
        self.WeighterHiddenSize = WeighterHiddenSize

    def GetWeights(self, feature, HiddenProjector, DownLinear, WeighterProjector, InputLen):
        BatchSize, ChannelNum, _ = feature.shape
        layer = HiddenProjector(feature.reshape(-1, self.HiddenSize)).view(-1, 1, self.WeighterHiddenSize)
        scores = [WeighterProjector(layer).squeeze(-1)]

        for _ in range(1, InputLen):
            padded = F.pad(layer, (0, 0, 1, 1))
            layer = DownLinear(torch.cat((padded[:, :-1], padded[:, 1:]), dim=-1))
            scores.append(WeighterProjector(layer).squeeze(-1))

        return torch.cat(scores, dim=1).view(BatchSize, ChannelNum, -1)
