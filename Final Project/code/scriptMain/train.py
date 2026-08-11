import os
import sys  
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

import config as cfg
from model import ESPCN, SRCNN
from dataset import get_dataloader
from utils import set_seed, write_config_log, write_result_log


def plot_learning_curve(
        logfile_dir: str,
        result_lists: list
    ): 
    epochs = len(result_lists['train_loss'])

    train_loss = result_lists['train_loss']
    val_loss = result_lists['val_loss']

    # Plot training loss
    plt.figure()
    plt.plot(range(epochs), train_loss)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training loss')
    plt.legend(['train'])
    plt.savefig(os.path.join(logfile_dir, 'train_loss.png'))

    # Plot training and validation loss
    plt.figure()
    plt.plot(range(epochs), val_loss)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('validation loss')
    plt.legend(['val'])
    plt.savefig(os.path.join(logfile_dir, 'val_loss.png'))

def train(
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        logfile_dir: str,
        model_save_dir: str,
        criterion: nn.Module,
        optimizer: torch.optim,
        scheduler: torch.optim,
        device: torch.device
    ):
    '''
    Training and validation process.
    - Args:
        - model: nn.Module, the model to be trained.
        - train_loader: DataLoader, the dataloader of training set.
        - val_loader: DataLoader, the dataloader of validation set.
        - logfile_dir: str, the directory to save the log files.
        - model_save_dir: str, the directory to save the best model.
        - criterion: nn.Module, the loss function.
        - optimizer: torch.optim, the optimizer.
        - scheduler: torch.optim.lr_scheduler, the learning rate scheduler.
        - device: torch.device, the device to run the model.
    - Returns:
        - None
    '''
    debug = True
    torch.cuda.empty_cache()

    train_loss_list, val_loss_list = [], []
    best_loss = 1e10
    for epoch in tqdm(range(cfg.epochs)):
        ##### TRAINING #####
        train_start_time = time.time()
        train_loss = 0.0
        model.train()
        for batch, data in enumerate(train_loader):
            sys.stdout.write(f'\r[{epoch + 1}/{cfg.epochs}] Train batch: {batch + 1} / {len(train_loader)}')
            sys.stdout.flush()
            y = data['y'].to(device)
            u = data['u'].to(device)
            v = data['v'].to(device)
            y_prev = data['y_prev'].to(device)
            u_prev = data['u_prev'].to(device)
            v_prev = data['v_prev'].to(device)
            y_next = data['y_next'].to(device)
            u_next = data['u_next'].to(device)
            v_next = data['v_next'].to(device)
            y_golden = data['y_golden'].to(device)
            u_golden = data['u_golden'].to(device)
            v_golden = data['v_golden'].to(device)
            
            y, u, v = model(y, y_prev, y_next, u, u_prev, u_next, v, v_prev, v_next)

            # Calculate loss.
            loss = (4*criterion(y, y_golden)+criterion(u, u_golden)+criterion(v, v_golden))/6
            # Backprop. (update model parameters)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # Evaluate.
            train_loss += loss.item()
        # Print training result
        train_time = time.time() - train_start_time
        train_loss /= len(train_loader)
        train_loss_list.append(train_loss)
        print()
        print(f'[{epoch + 1}/{cfg.epochs}] {train_time:.2f} sec(s) Train Loss: {train_loss:.5f}')

        ##### VALIDATION #####
        model.eval()
        with torch.no_grad():
            val_start_time = time.time()
            val_loss = 0.0
            for batch, data in enumerate(val_loader):
                sys.stdout.write(f'\r[{epoch + 1}/{cfg.epochs}] Val batch: {batch + 1} / {len(val_loader)}')
                sys.stdout.flush()

                y = data['y'].to(device)
                u = data['u'].to(device)
                v = data['v'].to(device)
                y_prev = data['y_prev'].to(device)
                u_prev = data['u_prev'].to(device)
                v_prev = data['v_prev'].to(device)
                y_next = data['y_next'].to(device)
                u_next = data['u_next'].to(device)
                v_next = data['v_next'].to(device)
                y_golden = data['y_golden'].to(device)
                u_golden = data['u_golden'].to(device)
                v_golden = data['v_golden'].to(device)
                y, u, v = model(y, y_prev, y_next, u, u_prev, u_next, v, v_prev, v_next)
                
                # Calculate loss.
                loss = (4*criterion(y, y_golden)+criterion(u, u_golden)+criterion(v, v_golden))/6

                val_loss += loss.item()

        # Print validation result
        val_time = time.time() - val_start_time
        val_loss /= len(val_loader)
        val_loss_list.append(val_loss)
        print()
        print(f'[{epoch + 1}/{cfg.epochs}] {val_time:.2f} sec(s) Val Loss: {val_loss:.5f}')
        
        # Scheduler step
        scheduler.step()

        ##### WRITE LOG #####
        is_better = val_loss <= best_loss
        epoch_time = train_time + val_time
        write_result_log(os.path.join(logfile_dir, 'result_log.txt'),
                         epoch, epoch_time,
                         train_loss, val_loss,
                         is_better)

        ##### SAVE THE BEST MODEL #####
        if is_better:
            print(f'[{epoch + 1}/{cfg.epochs}] Save best model to {model_save_dir} ...')
            torch.save(model.state_dict(),
                       os.path.join(model_save_dir, 'model_best.pth'))
            best_loss = val_loss

        ##### PLOT LEARNING CURVE #####
        ##### TODO: check plot_learning_curve() in this file #####
        current_result_lists = {
            'train_loss': train_loss_list,
            'val_loss': val_loss_list
        }
        plot_learning_curve(logfile_dir, current_result_lists)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', 
                        help='dataset directory', 
                        type=str, 
                        default='../hw2_data/p2_data/')
    args = parser.parse_args()

    dataset_dir = args.dataset_dir

    # Experiment name
    exp_name = datetime.now().strftime('_%Y_%m_%d_%H_%M_%S')

    # Write log file for config
    logfile_dir = os.path.join('./model', exp_name, 'log')
    os.makedirs(logfile_dir, exist_ok=True)
    write_config_log(os.path.join(logfile_dir, 'config_log.txt'))

    # Fix a random seed for reproducibility
    set_seed(cfg.seed)

    # Check if GPU is available, otherwise CPU is used
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    ##### MODEL #####
    model_save_dir = os.path.join('./model', exp_name, 'model')
    os.makedirs(model_save_dir, exist_ok=True)

    model = SRCNN()

    model.to(device)

    ##### DATALOADER #####
    train_loader, val_loader = get_dataloader(batch_size=cfg.batch_size)

    ##### LOSS & OPTIMIZER #####
    criterion = nn.MSELoss()
    if cfg.use_adam:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                                    momentum=0.9, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                     milestones=cfg.milestones,
                                                     gamma=0.1)
    
    ##### TRAINING & VALIDATION #####
    train(model=model,
          train_loader=train_loader,
          val_loader=val_loader,
          logfile_dir=logfile_dir,
          model_save_dir=model_save_dir,
          criterion=criterion,
          optimizer=optimizer,
          scheduler=scheduler,
          device=device)
    
if __name__ == '__main__':
    main()
