import os
import json

class Config:
    def __init__(self, args):
        """Integrate command line arguments and config files"""
        self.args = args
        
        # Model configuration
        self.model = {
            "type": "resnet_output30_rh",
            "node_size": args.node_size,
            "num_blocks": args.num_blocks,
            "activation": args.activation,
            "dropout": args.dropout
        }
        
        # Training configuration
        self.training = {
            "epochs": args.epoch,
            "batch_size": args.train_batch,
            "workers": args.workers,
            "noise_std": args.noise_std,
            "lr": args.lr,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "optimizer": args.optim,
            "lr_strategy": args.lr_strategy
        }
        
        # Data configuration
        self.data = {
            "data_dir": args.data_dir,
            "output_type": args.output_type,
            "rh_alpha": args.rh_alpha
        }
        
        # Checkpoint configuration
        self.checkpoint = {
            "dir": args.checkpoint,
            "resume": args.resume,
            "start_epoch": args.start_epoch
        }

        # Load pre-trained model configuration
        if args.non_rh_model_config:
            with open(args.non_rh_model_config, 'r') as f:
                self.non_rh_model = json.load(f)
        else:
            self.non_rh_model = None

    def save(self, path):
        """Save configuration to file"""
        config_dict = {
            "model": self.model,
            "training": self.training,
            "data": self.data,
            "checkpoint": self.checkpoint,
            "non_rh_model": self.non_rh_model
        }
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=4)
