from arbitrary.TrainAndTestArbitrary import _TrainArbitrary
from modules.TrainAndTestFast import _CreateTrainingOptimizer


def TrainModel(model, configs):
    optimizer = _CreateTrainingOptimizer(model, configs, configs['model']['LearningRate'], PrintExecutionInfo=True)
    return _TrainArbitrary(model, configs, optimizer)
