import torch
import pandas as pd
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.LoadModel import LoadNewModel
from datetime import datetime

import os
from omegaconf import OmegaConf
import hydra
import json
import math
from time import sleep
import random

import torch._dynamo

torch._dynamo.config.cache_size_limit = 32


configs = {}
@hydra.main(version_base=None, config_path="../config", config_name="general")
def LoadConfigs(cfg):
    global configs
    configs = OmegaConf.to_container(cfg, resolve=True)
    configs['device'] = torch.device(configs['device'])
    configs['StartTime'] = datetime.now().strftime("%Y_%m_%d_%H.%M.%S")

    return configs
LoadConfigs()

os.makedirs('models', exist_ok=True)
with open('models/' + configs['model']['name'] + 'Arbitrary' + configs['StartTime'] + '.json', 'w') as file:
    json.dump(str(configs), file)


RandomSeed = 42
torch.manual_seed(RandomSeed)
np.random.seed(RandomSeed)
random.seed(RandomSeed)

torch.backends.cudnn.benchmark = False

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model = LoadNewModel(configs)


if configs['model']['name'] == 'OrangeTreeFast':
    from arbitrary.TrainAndTestFastArbitrary import TrainModel
    model = TrainModel(model, configs)
elif configs['model']['name'] == 'OrangeTree':
    from arbitrary.TrainAndTestArbitrary import TrainModel
    model = TrainModel(model, configs)
