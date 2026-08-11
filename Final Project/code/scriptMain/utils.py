import os
import csv
import json
import random
import numpy as np
import torch

import config as cfg

##### For Training #####
def set_seed(seed):
    ''' set random seeds '''
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.manual_seed(seed)

def write_config_log(logfile_path):
    ''' write experiment log file for config '''
    with open(logfile_path, 'w') as f:
        f.write(f'Num epochs      = {cfg.epochs}\n')
        f.write(f'Batch size      = {cfg.batch_size}\n')
        f.write(f'Use adam        = {cfg.use_adam}\n')
        f.write(f'Learning rate   = {cfg.lr}\n')
        f.write(f'Scheduler step  = {cfg.milestones}\n')

def write_result_log(logfile_path, epoch, epoch_time, train_loss, val_loss, is_better):
    ''' write experiment log file for result of each epoch '''
    with open(logfile_path, 'a') as f:
        f.write(f'[{epoch + 1}/{cfg.epochs}] {epoch_time:.2f} sec(s) | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}')
        if is_better:
            f.write(' -> val best (acc)')
        f.write('\n')