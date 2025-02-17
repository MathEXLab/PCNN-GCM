import os
import random
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import numpy as np
from utils import (
    PostDatasetDisk, 
    cosine_lr, 
    AverageMeter,
    Logger
)
from models import ResNet_output30_RH, RHMaskLoss
from offline_test_all_models_thick import load_models
import multiprocessing as mp

def setup_environment(args):
    """Setup environment and random seeds"""
    if args.manualSeed is None:
        args.manualSeed = random.randint(1, 10000)
    random.seed(args.manualSeed)
    torch.manual_seed(args.manualSeed)
    np.random.seed(args.manualSeed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.manualSeed)
    cudnn.benchmark = True

def load_non_rh_model(config):
    """Load pre-trained model based on output type"""
    if config.data["output_type"] == "0-29":
        return load_models(
            config.non_rh_model["0-29"]["ckpt_path"],
            None, None, None
        )["0_29"]
    elif config.data["output_type"] == "30-59":
        return load_models(
            None,
            config.non_rh_model["30-59"]["ckpt_path"],
            None, None
        )["30_59"]
    return None

def train_epoch(model, trainloader, criterion, optimizer, config):
    """Train for one epoch"""
    model.train()
    losses = AverageMeter()
    
    for iter, batch in enumerate(trainloader):
        # Update learning rate
        lr = cosine_lr(
            optimizer, 
            config.training["lr"], 
            iter, 
            len(trainloader) * config.training["epochs"]
        )
        
        # Process batch data
        batch[0] = batch[0].reshape(-1, batch[0].shape[-1])
        batch[1] = batch[1].reshape(-1, batch[1].shape[-1])
        
        # Adjust target based on output type
        if config.data["output_type"] == '0-29':
            batch[1] = batch[1][:, :30] - batch[0][:,122:]  # Residual learning for Q
        elif config.data["output_type"] == '30-59':
            batch[1] = batch[1][:, 30:60] - batch[0][:,122:]  # Residual learning for T
            
        # Forward and backward pass
        points_x, points_y = (batch[0].float()).cuda(), (batch[1].float()).cuda()
        outputs_y = model(points_x)
        loss = criterion(points_x, config.data["output_type"], outputs_y, points_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update statistics
        losses.update(loss.item(), batch[0].size(0))
        
        if iter % 10 == 0:
            print(f'Iter: [{iter}/{len(trainloader)}] Loss: {losses.avg:.4f} LR: {lr:.6f}')
            
    return losses.avg

def main(config):
    # Load pre-trained model for physical constraints
    non_rh_model = load_non_rh_model(config)
    
    # Create RH model
    model = ResNet_output30_RH(
        config.model["node_size"],
        config.model["activation"],
        config.model["num_blocks"]
    )
    model = torch.nn.DataParallel(model).cuda()
    
    # Setup optimizer
    if config.training["optimizer"] == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.training["lr"],
            weight_decay=config.training["weight_decay"]
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training["lr"],
            momentum=config.training["momentum"],
            weight_decay=config.training["weight_decay"]
        )
    
    # Setup loss with RH physical constraint
    criterion = RHMaskLoss(get_inverse())
    
    # Setup data loader
    mp.set_start_method("spawn")
    training_set = PostDatasetDisk(
        file_names=train_files,
        is_train=True,
        noise_std=config.training["noise_std"],
        non_rh_model=non_rh_model
    )
    trainloader = torch.utils.data.DataLoader(
        training_set,
        batch_size=config.training["batch_size"],
        shuffle=True,
        num_workers=config.training["workers"]
    )
    
    # Training loop
    logger = Logger(os.path.join(config.checkpoint["dir"], 'train.log'))
    for epoch in range(config.training["epochs"]):
        print(f'\nEpoch: [{epoch+1}/{config.training["epochs"]}]')
        
        # Train one epoch
        train_loss = train_epoch(model, trainloader, criterion, optimizer, config)
        
        # Log results
        logger.write(f'Epoch: {epoch+1} Loss: {train_loss:.4f}\n')
        
        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            state = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }
            save_checkpoint(
                state,
                checkpoint=config.checkpoint["dir"],
                filename=f'checkpoint_epoch{epoch+1}.pth.tar'
            )

if __name__ == '__main__':
    from argsparser import get_argparser
    from config import Config
    
    # Parse arguments and create config
    parser = get_argparser()
    args = parser.parse_args()
    config = Config(args)
    
    # Setup and start training
    setup_environment(args)
    main(config)
