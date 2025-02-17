import torch
import torch.nn as nn
import numpy as np
from models import ResNet_output30_RH
from utils import PostDatasetDisk
import json
import time
from torch.utils import data

def load_model(config_path, checkpoint_path):
    """Load trained RH model from checkpoint"""
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Create model
    model = ResNet_output30_RH(
        config["model"]["node_size"],
        config["model"]["activation"],
        config["model"]["num_blocks"]
    )
    model = torch.nn.DataParallel(model).cuda()
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    return model

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics"""
    var = np.var(y_true)
    std = np.std(y_true)
    mse = np.mean((y_true-y_pred)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred-y_true))
    max_ae = np.max(np.abs(y_pred-y_true))
    bias = np.mean(y_pred-y_true)
    r2 = 1 - mse/var
    
    return {
        "var": float(var),
        "std": float(std),
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "max_ae": float(max_ae),
        "bias": float(bias),
        "r2": float(r2)
    }

def inference(model, dataloader):
    """Run inference on test dataset"""
    y_pred = []
    y_true = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Process batch data
            x, y = batch
            x = x.reshape(-1, x.shape[-1]).float().cuda()
            y = y.reshape(-1, y.shape[-1])
            
            # Forward pass
            outputs = model(x)
            
            # Collect predictions and ground truth
            y_pred.append(outputs.cpu().numpy())
            y_true.append(y.numpy())
    
    # Concatenate all batches
    y_pred = np.concatenate(y_pred, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    
    return y_pred, y_true

def main(args):
    # Load model
    model = load_model(args.config, args.checkpoint)
    
    # Create data loader
    test_dataset = PostDatasetDisk(
        file_names=args.test_files,
        is_train=False,
        noise_std=0,
        silent=True
    )
    test_loader = data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=False
    )
    
    # Run inference
    y_pred, y_true = inference(model, test_loader)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    # Save results
    results = {
        "metrics": metrics,
        "config_path": args.config,
        "checkpoint_path": args.checkpoint,
        "test_files": args.test_files
    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=4)
    
    print("Results saved to:", args.output)
    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to model config file")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--test_files", required=True, nargs='+', help="List of test file paths")
    parser.add_argument("--output", required=True, help="Path to save results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
    parser.add_argument("--workers", type=int, default=4, help="Number of data loading workers")
    
    args = parser.parse_args()
    main(args)
