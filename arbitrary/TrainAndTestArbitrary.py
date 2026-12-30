import random

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from modules.LoadData import LoadData, LoadTSData
from modules.TrainAndTestFast import _CalculateLoss, _EvaluateDatasetsWithSharedEncoder, _ValidateLengthPairs


def _LoadDatasets(configs):
    dataset = configs['dataset']
    InputRange = dataset['InputRange']
    OutputRange = dataset['OutputRange']
    InputLen = dataset['InputLen']
    TargetLen = dataset['TargetLen']
    _ValidateLengthPairs(InputLen, TargetLen)
    if not InputLen or any(type(length) is not int or length < 1 for length in InputLen + TargetLen):
        raise ValueError('Validation and test require positive length pairs.')
    for bounds in (InputRange, OutputRange):
        if len(bounds) != 2 or any(type(length) is not int for length in bounds) or not 1 <= bounds[0] <= bounds[1]:
            raise ValueError('InputRange and OutputRange must be [minimum, maximum] with positive lengths.')

    MaxInputLen = InputRange[1]
    MaxTargetLen = OutputRange[1]
    TrainTS, ValidateTS, TestTS = LoadData(configs, MaxInputLen, MaxTargetLen)
    TrainDataset = LoadTSData(configs, TrainTS, MaxInputLen, MaxTargetLen)
    if len(TrainDataset) < configs['model']['BatchSize']:
        raise ValueError('The maximum training window needs at least one full batch.')

    print(f"Training with dynamic lengths: Input {InputRange}, Output {OutputRange}")
    print('Train Sample Number:', len(TrainDataset))

    DataSplits = {MaxInputLen: (ValidateTS, TestTS)}
    ValDatasets = []
    TestDatasets = []
    for length, horizon in zip(InputLen, TargetLen):
        if length not in DataSplits:
            DataSplits[length] = LoadData(configs, length, horizon)[1:]
        ValidateTS, TestTS = DataSplits[length]
        ValDatasets.append(LoadTSData(configs, ValidateTS, length, horizon))
        TestDatasets.append(LoadTSData(configs, TestTS, length, horizon))
        if not len(ValDatasets[-1]) or not len(TestDatasets[-1]):
            raise ValueError(f'No validation or test samples for {length}-{horizon}.')
        print('InputLen: ', length, ',TargetLen: ', horizon)
        print('Val Sample Number:', len(ValDatasets[-1]))
        print('Test Sample Number:', len(TestDatasets[-1]))

    return TrainDataset, ValDatasets, TestDatasets


def _TrainEpoch(model, TrainDataLoader, optimizer, configs):
    InputRange = configs['dataset']['InputRange']
    OutputRange = configs['dataset']['OutputRange']
    device = configs['device']
    TrainTotals = torch.zeros(3, device=device)
    TrainTotalCount = 0

    model.train()
    for MaxInput, MaxTarget in TrainDataLoader:
        InputLen = random.randint(*InputRange)
        TargetLen = random.randint(*OutputRange)
        x = MaxInput[:, -InputLen:, :].to(device)
        y = MaxTarget[:, :TargetLen, :].to(device)

        output = model(x, TargetLen)
        MSELoss, MAELoss, loss = _CalculateLoss(output, y, configs)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        TrainTotals += torch.stack((MSELoss.detach(), MAELoss.detach(), loss.detach())) * len(x)
        TrainTotalCount += len(x)

    return (TrainTotals / TrainTotalCount).tolist()


def _EvaluateModel(model, ValDatasets, TestDatasets, configs):
    InputLen = configs['dataset']['InputLen']
    TargetLen = configs['dataset']['TargetLen']
    ValidateMetrics = _EvaluateDatasetsWithSharedEncoder(model, ValDatasets, configs)
    TestMetrics = _EvaluateDatasetsWithSharedEncoder(model, TestDatasets, configs)

    for i in range(len(InputLen)):
        print('InputLen: ', InputLen[i], ',TargetLen: ', TargetLen[i])
        for name, validation, test in zip(('MSE', 'MAE', 'Loss'), ValidateMetrics, TestMetrics):
            print(f"Validate {name}: {validation[i]:.5f} \t Test {name}: {test[i]:.5f}")

    ValidateAverage = np.mean(ValidateMetrics, axis=1)
    TestAverage = np.mean(TestMetrics, axis=1)
    if len(InputLen) > 1:
        for name, validation, test in zip(('MSE', 'MAE', 'Loss'), ValidateAverage, TestAverage):
            print(f"All Length AVG Validate {name}: {validation:.5f} \t All Length AVG Test {name}: {test:.5f}")

    return ValidateAverage[2], TestAverage


def _TrainArbitrary(model, configs, optimizer):
    settings = configs['model']
    EpochNum = settings['EpochNum']
    if EpochNum < 1:
        raise ValueError('EpochNum must be positive.')
    NowLearningRate = settings['LearningRate']
    SavePath = 'models/' + settings['name'] + 'Arbitrary' + configs['StartTime'] + '.pth'
    TrainDataset, ValDatasets, TestDatasets = _LoadDatasets(configs)
    TrainDataLoader = DataLoader(TrainDataset, batch_size=settings['BatchSize'], shuffle=True, drop_last=True)

    BestValidateLoss = float('inf')
    NoImprovementCount = 0
    RollBackCount = 0
    NowPatience = settings['patience']
    BestEpoch = 0
    epoch = 0

    print('Train with', configs['LossFunction'], 'Loss', '\n\n')
    while epoch < EpochNum:
        print(f"Epoch [{epoch + 1}/{EpochNum}]", flush=True)
        TrainMSE, TrainMAE, TrainLoss = _TrainEpoch(model, TrainDataLoader, optimizer, configs)
        print(f"Train MSE: {TrainMSE:.5f}")
        print(f"Train MAE: {TrainMAE:.5f}")
        print(f"Train Loss: {TrainLoss:.5f}")

        ValidateLoss, TestAverage = _EvaluateModel(model, ValDatasets, TestDatasets, configs)
        if not np.isfinite(ValidateLoss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch + 1}.")
        if ValidateLoss < BestValidateLoss:
            NowPatience = settings['patience']
            NoImprovementCount = 0
            RollBackCount = 0
            BestValidateLoss = ValidateLoss
            BestTestMSE, BestTestMAE, BestTestLoss = TestAverage
            BestEpoch = epoch
            torch.save(model, SavePath)
            print(f"Model saved: {SavePath} (Validate loss improved)")
        else:
            NoImprovementCount += 1

        if NoImprovementCount >= settings['ReduceLRThreshold']:
            NowPatience -= 1
            NowLearningRate *= settings['LearningRateReducer']
            for group in optimizer.param_groups:
                group['lr'] = NowLearningRate
            print(f"Reducing learning rate to {NowLearningRate:.6f} due to no improvement in validation loss.")
            NoImprovementCount = 0
            if settings['RollBack']:
                RollBackCount += 1
                if RollBackCount > settings['MaxContinuousRollBack']:
                    print("Reached maximum continuous rollbacks, stopping training.")
                    break
                model.load_state_dict(torch.load(SavePath, map_location='cpu', weights_only=False).state_dict())
                optimizer.state.clear()
                epoch = BestEpoch
                print(f"Jumping back to epoch {BestEpoch + 1}")

        epoch += 1
        if NowPatience <= 0:
            print("Early stopping triggered due to patience exhaustion.")
            break
        print('\n')

    print(f"\nBest Epoch: {BestEpoch + 1}")
    print(f"Best Validate Loss: {BestValidateLoss:.10f}")
    print(f"Best Test MSE: {BestTestMSE:.10f}")
    print(f"Best Test MAE: {BestTestMAE:.10f}")
    print(f"Best Test Loss: {BestTestLoss:.10f}")
    return model


def TrainModel(model, configs):
    optimizer = Adam(model.parameters(), lr=configs['model']['LearningRate'])
    return _TrainArbitrary(model, configs, optimizer)
