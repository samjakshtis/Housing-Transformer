# main.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
import numpy as np
import pandas as pd
import os
import json
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import wandb
from typing import Dict, List, Tuple

from config import cfg
from dataset import get_dataloaders
from model import create_model
from utils import setup_logging, save_checkpoint, load_checkpoint, plot_training_curves

class MultimodalHousingTrainer:
    """Trainer class for the multimodal housing transformer"""
    
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss functions
        self.price_criterion = nn.MSELoss()
        self.auxiliary_criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.LEARNING_RATE,
            weight_decay=cfg.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=cfg.LEARNING_RATE,
            epochs=cfg.NUM_EPOCHS,
            steps_per_epoch=len(train_loader),
            pct_start=0.1
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        # Setup logging
        self.logger = setup_logging()
        
        # Initialize wandb if available
        try:
            wandb.init(
                project="multimodal-housing-transformer",
                config=vars(cfg),
                name=f"housing_transformer_{cfg.FUSION_STRATEGY}"
            )
        except:
            self.logger.warning("Wandb not available, continuing without it")
            wandb = None
    
    def compute_loss(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute total loss including auxiliary tasks"""
        losses = {}
        
        # Main price prediction loss
        price_loss = self.price_criterion(outputs['price_prediction'].squeeze(), targets['prices'])
        losses['price'] = price_loss
        
        # Auxiliary task losses
        auxiliary_loss = 0
        if 'auxiliary_predictions' in outputs:
            for task, prediction in outputs['auxiliary_predictions'].items():
                if task in targets:
                    task_loss = self.auxiliary_criterion(prediction, targets[task])
                    auxiliary_loss += task_loss
                    losses[f'aux_{task}'] = task_loss
        
        # Total loss
        total_loss = price_loss + cfg.LOSS_WEIGHTS['auxiliary_tasks'] * auxiliary_loss
        losses['total'] = total_loss
        
        return losses
    
    def compute_metrics(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Compute evaluation metrics"""
        metrics = {}
        
        # Price prediction metrics
        pred_prices = outputs['price_prediction'].squeeze().detach().cpu().numpy()
        true_prices = targets['prices'].detach().cpu().numpy()
        
        metrics['mse'] = mean_squared_error(true_prices, pred_prices)
        metrics['mae'] = mean_absolute_error(true_prices, pred_prices)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['r2'] = r2_score(true_prices, pred_prices)
        
        # Price percentage error
        percentage_error = np.abs(pred_prices - true_prices) / true_prices * 100
        metrics['mean_percentage_error'] = np.mean(percentage_error)
        metrics['median_percentage_error'] = np.median(percentage_error)
        
        return metrics
    
    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        all_metrics = []
        
        progress_bar = tqdm(self.train_loader, desc=f"Training Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch)
            
            # Compute loss
            losses = self.compute_loss(outputs, batch)
            total_loss += losses['total'].item()
            
            # Backward pass
            losses['total'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            
            # Compute metrics
            metrics = self.compute_metrics(outputs, batch)
            all_metrics.append(metrics)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{losses['total'].item():.4f}",
                'RMSE': f"{metrics['rmse']:.2f}",
                'R2': f"{metrics['r2']:.3f}"
            })
            
            # Log to wandb
            if wandb:
                wandb.log({
                    'train/batch_loss': losses['total'].item(),
                    'train/batch_rmse': metrics['rmse'],
                    'train/batch_r2': metrics['r2'],
                    'train/learning_rate': self.scheduler.get_last_lr()[0]
                })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0].keys()}
        
        return avg_loss, avg_metrics
    
    def validate_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        all_metrics = []
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc=f"Validation Epoch {self.current_epoch + 1}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(batch)
                
                # Compute loss
                losses = self.compute_loss(outputs, batch)
                total_loss += losses['total'].item()
                
                # Compute metrics
                metrics = self.compute_metrics(outputs, batch)
                all_metrics.append(metrics)
                
                # Update progress bar
                progress_bar.set_postfix({
                    'Loss': f"{losses['total'].item():.4f}",
                    'RMSE': f"{metrics['rmse']:.2f}",
                    'R2': f"{metrics['r2']:.3f}"
                })
        
        avg_loss = total_loss / len(self.val_loader)
        avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0].keys()}
        
        return avg_loss, avg_metrics
    
    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")
        
        for epoch in range(cfg.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_metrics = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate_epoch()
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_metrics.append(train_metrics)
            self.val_metrics.append(val_metrics)
            
            # Log results
            self.logger.info(
                f"Epoch {epoch + 1}/{cfg.NUM_EPOCHS} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Train R2: {train_metrics['r2']:.3f}, Val R2: {val_metrics['r2']:.3f}"
            )
            
            # Log to wandb
            if wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train/loss': train_loss,
                    'val/loss': val_loss,
                    'train/rmse': train_metrics['rmse'],
                    'val/rmse': val_metrics['rmse'],
                    'train/r2': train_metrics['r2'],
                    'val/r2': val_metrics['r2'],
                    'train/mae': train_metrics['mae'],
                    'val/mae': val_metrics['mae']
                })
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(
                    self.model, self.optimizer, epoch, val_loss,
                    f"best_model_epoch_{epoch + 1}.pth"
                )
                self.logger.info(f"New best model saved with validation loss: {val_loss:.4f}")
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                save_checkpoint(
                    self.model, self.optimizer, epoch, val_loss,
                    f"checkpoint_epoch_{epoch + 1}.pth"
                )
        
        # Plot training curves
        plot_training_curves(self.train_losses, self.val_losses, self.train_metrics, self.val_metrics)
        
        self.logger.info("Training completed!")
        if wandb:
            wandb.finish()

def create_sample_data():
    """Create sample data for testing if no real data exists"""
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    os.makedirs(cfg.IMAGE_DIR, exist_ok=True)
    
    # Create sample CSV
    sample_data = {
        'id': range(100),
        'price': np.random.uniform(200000, 800000, 100),
        'sq_ft': np.random.uniform(800, 3000, 100),
        'beds': np.random.randint(1, 6, 100),
        'baths': np.random.uniform(1, 4, 100),
        'year_built': np.random.randint(1950, 2023, 100),
        'lot_size': np.random.uniform(2000, 10000, 100),
        'price_per_sqft': np.random.uniform(100, 400, 100),
        'days_on_market': np.random.randint(1, 365, 100),
        'zip_code': np.random.randint(10000, 99999, 100),
        'neighborhood': np.random.choice(['Downtown', 'Suburbs', 'Rural', 'Urban'], 100),
        'property_type': np.random.choice(['Single Family', 'Condo', 'Townhouse', 'Apartment'], 100),
        'condition': np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], 100),
        'style': np.random.choice(['Modern', 'Traditional', 'Contemporary', 'Victorian'], 100),
        'heating_type': np.random.choice(['Forced Air', 'Radiant', 'Heat Pump', 'Baseboard'], 100),
        'latitude': np.random.uniform(40.0, 45.0, 100),
        'longitude': np.random.uniform(-75.0, -70.0, 100),
        'text_description': [
            f"Beautiful {np.random.choice(['modern', 'traditional', 'contemporary'])} home with {np.random.randint(2, 5)} bedrooms and {np.random.randint(2, 4)} bathrooms. "
            f"Located in a {np.random.choice(['quiet', 'vibrant', 'family-friendly'])} neighborhood. "
            f"Features include {np.random.choice(['hardwood floors', 'granite countertops', 'stainless steel appliances', 'fireplace'])}."
            for _ in range(100)
        ],
        'image_paths': ['sample_image.jpg'] * 100
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv(cfg.LISTINGS_CSV, index=False)
    
    # Create a sample image
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (224, 224), color='white')
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 174, 174], outline='black', width=3)
    draw.text((100, 100), "SAMPLE", fill='black')
    img.save(os.path.join(cfg.IMAGE_DIR, 'sample_image.jpg'))
    
    print(f"Sample data created in {cfg.DATA_DIR}")

def main():
    """Main function"""
    print("🚀 Starting Multimodal Housing Transformer Training")
    
    # Check if data exists, create sample if not
    if not os.path.exists(cfg.LISTINGS_CSV):
        print("No data found. Creating sample data...")
        create_sample_data()
    
    # Setup device
    device = torch.device(cfg.DEVICE)
    print(f"Using device: {device}")
    
    # Check MPS availability
    if device.type == 'mps':
        print("✅ Apple Silicon GPU (MPS) is available!")
        print(f"MPS built: {torch.backends.mps.is_built()}")
        print("🚀 M1 Pro GPU detected - training will be much faster!")
        # Optimize for M1 Pro
        torch.backends.mps.empty_cache()  # Clear GPU memory
    elif device.type == 'cuda':
        print("✅ NVIDIA GPU is available!")
    else:
        print("⚠️ Using CPU - training will be slower")
    
    # Get dataloaders
    print("Loading data...")
    train_loader, val_loader, modality_tokenizer, image_tokenizer = get_dataloaders(cfg)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = create_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = MultimodalHousingTrainer(model, train_loader, val_loader, device)
    
    # Start training
    trainer.train()
    
    print("✅ Training completed successfully!")

if __name__ == "__main__":
    main()
