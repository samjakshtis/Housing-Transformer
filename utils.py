# utils.py
import torch
import os
import logging
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime

from config import cfg

def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, 
                   epoch: int, val_loss: float, filename: str):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'timestamp': datetime.now().isoformat()
    }
    
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(checkpoint, os.path.join('checkpoints', filename))
    print(f"Checkpoint saved: {filename}")

def load_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, 
                   checkpoint_path: str) -> Tuple[int, float]:
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    val_loss = checkpoint['val_loss']
    
    print(f"Checkpoint loaded from epoch {epoch} with validation loss: {val_loss:.4f}")
    return epoch, val_loss

def plot_training_curves(train_losses: List[float], val_losses: List[float], 
                        train_metrics: List[Dict], val_metrics: List[Dict]):
    """Plot training curves and metrics"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, train_losses, 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Val Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # RMSE
    train_rmse = [m['rmse'] for m in train_metrics]
    val_rmse = [m['rmse'] for m in val_metrics]
    axes[0, 1].plot(epochs, train_rmse, 'b-', label='Train RMSE')
    axes[0, 1].plot(epochs, val_rmse, 'r-', label='Val RMSE')
    axes[0, 1].set_title('RMSE')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # R² Score
    train_r2 = [m['r2'] for m in train_metrics]
    val_r2 = [m['r2'] for m in val_metrics]
    axes[0, 2].plot(epochs, train_r2, 'b-', label='Train R²')
    axes[0, 2].plot(epochs, val_r2, 'r-', label='Val R²')
    axes[0, 2].set_title('R² Score')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('R²')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # MAE
    train_mae = [m['mae'] for m in train_metrics]
    val_mae = [m['mae'] for m in val_metrics]
    axes[1, 0].plot(epochs, train_mae, 'b-', label='Train MAE')
    axes[1, 0].plot(epochs, val_mae, 'r-', label='Val MAE')
    axes[1, 0].set_title('Mean Absolute Error')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Percentage Error
    train_percent = [m['mean_percentage_error'] for m in train_metrics]
    val_percent = [m['mean_percentage_error'] for m in val_metrics]
    axes[1, 1].plot(epochs, train_percent, 'b-', label='Train % Error')
    axes[1, 1].plot(epochs, val_percent, 'r-', label='Val % Error')
    axes[1, 1].set_title('Mean Percentage Error')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Percentage Error (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Loss ratio (train/val)
    loss_ratio = [t/v if v > 0 else 0 for t, v in zip(train_losses, val_losses)]
    axes[1, 2].plot(epochs, loss_ratio, 'g-', label='Train/Val Loss Ratio')
    axes[1, 2].axhline(y=1, color='r', linestyle='--', alpha=0.5)
    axes[1, 2].set_title('Train/Val Loss Ratio')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Ratio')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def visualize_predictions(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader, 
                         device: torch.device, num_samples: int = 10):
    """Visualize model predictions vs actual values"""
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(batch)
            pred = outputs['price_prediction'].squeeze().cpu().numpy()
            actual = batch['prices'].cpu().numpy()
            
            predictions.extend(pred)
            actuals.extend(actual)
            
            if len(predictions) >= num_samples:
                break
    
    predictions = np.array(predictions[:num_samples])
    actuals = np.array(actuals[:num_samples])
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    ax1.scatter(actuals, predictions, alpha=0.6)
    ax1.plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual Price')
    ax1.set_ylabel('Predicted Price')
    ax1.set_title('Predicted vs Actual Prices')
    ax1.grid(True, alpha=0.3)
    
    # Error distribution
    errors = predictions - actuals
    ax2.hist(errors, bins=20, alpha=0.7, edgecolor='black')
    ax2.axvline(x=0, color='r', linestyle='--', alpha=0.8)
    ax2.set_xlabel('Prediction Error')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Prediction Error Distribution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prediction_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    mse = np.mean((predictions - actuals) ** 2)
    mae = np.mean(np.abs(predictions - actuals))
    r2 = 1 - np.sum((actuals - predictions) ** 2) / np.sum((actuals - np.mean(actuals)) ** 2)
    
    print(f"Sample Statistics:")
    print(f"MSE: {mse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R²: {r2:.3f}")

def analyze_modality_importance(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader, 
                               device: torch.device) -> Dict[str, float]:
    """Analyze the importance of different modalities by ablation study"""
    model.eval()
    baseline_metrics = {}
    modality_importance = {}
    
    # Get baseline performance
    with torch.no_grad():
        total_loss = 0
        total_samples = 0
        
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(batch)
            loss = torch.nn.functional.mse_loss(outputs['price_prediction'].squeeze(), batch['prices'])
            total_loss += loss.item()
            total_samples += len(batch['prices'])
        
        baseline_loss = total_loss / total_samples
    
    # Test each modality by masking it
    modalities = ['image', 'text', 'numerical', 'categorical', 'location']
    
    for modality in modalities:
        with torch.no_grad():
            total_loss = 0
            total_samples = 0
            
            for batch in dataloader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Mask the specific modality
                if modality == 'image' and 'image_tokens' in batch:
                    batch['image_tokens'] = torch.zeros_like(batch['image_tokens'])
                elif modality == 'text' and 'text_input_ids' in batch:
                    batch['text_input_ids'] = torch.zeros_like(batch['text_input_ids'])
                elif modality == 'numerical' and 'numerical_tokens' in batch:
                    batch['numerical_tokens'] = torch.zeros_like(batch['numerical_tokens'])
                elif modality == 'categorical' and 'categorical_tokens' in batch:
                    batch['categorical_tokens'] = torch.zeros_like(batch['categorical_tokens'])
                elif modality == 'location' and 'location_tokens' in batch:
                    batch['location_tokens'] = torch.zeros_like(batch['location_tokens'])
                
                outputs = model(batch)
                loss = torch.nn.functional.mse_loss(outputs['price_prediction'].squeeze(), batch['prices'])
                total_loss += loss.item()
                total_samples += len(batch['prices'])
            
            masked_loss = total_loss / total_samples
            importance = (masked_loss - baseline_loss) / baseline_loss * 100
            modality_importance[modality] = importance
    
    return modality_importance

def save_model_summary(model: torch.nn.Module, filename: str = "model_summary.txt"):
    """Save a detailed summary of the model architecture"""
    with open(filename, 'w') as f:
        f.write("Multimodal Housing Transformer Model Summary\n")
        f.write("=" * 50 + "\n\n")
        
        # Model parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        f.write(f"Total Parameters: {total_params:,}\n")
        f.write(f"Trainable Parameters: {trainable_params:,}\n\n")
        
        # Model architecture
        f.write("Model Architecture:\n")
        f.write("-" * 20 + "\n")
        
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules
                f.write(f"{name}: {module}\n")
                if hasattr(module, 'weight') and module.weight is not None:
                    f.write(f"  Weight shape: {module.weight.shape}\n")
        
        f.write("\n" + "=" * 50 + "\n")
    
    print(f"Model summary saved to {filename}")

def create_inference_script(model_path: str, output_path: str = "inference.py"):
    """Create a standalone inference script"""
    inference_code = '''# inference.py
import torch
import torch.nn as nn
from transformers import AutoTokenizer
import numpy as np
from PIL import Image
import pandas as pd
from torchvision import transforms
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json

# Import your model and config
from model import create_model
from config import cfg

class HousingPredictor:
    def __init__(self, model_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = create_model().to(self.device)
        
        # Load trained model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load tokenizers (you'll need to save these during training)
        self.load_tokenizers()
    
    def load_tokenizers(self):
        """Load the trained tokenizers"""
        # This is a simplified version - you'll need to save/load your actual tokenizers
        self.text_tokenizer = AutoTokenizer.from_pretrained(cfg.BERT_MODEL_NAME)
        
        # Load scalers and encoders (you'll need to save these during training)
        # self.numerical_scaler = joblib.load('numerical_scaler.pkl')
        # self.categorical_encoders = joblib.load('categorical_encoders.pkl')
    
    def predict(self, image_path: str, text_description: str, 
                numerical_features: dict, categorical_features: dict,
                location_features: dict) -> float:
        """Predict house price from multimodal inputs"""
        
        # Prepare inputs (simplified - you'll need to implement proper tokenization)
        batch = self.prepare_batch(image_path, text_description, 
                                 numerical_features, categorical_features, location_features)
        
        with torch.no_grad():
            outputs = self.model(batch)
            prediction = outputs['price_prediction'].item()
        
        return prediction
    
    def prepare_batch(self, image_path: str, text_description: str,
                     numerical_features: dict, categorical_features: dict,
                     location_features: dict) -> dict:
        """Prepare a batch for inference"""
        # This is a simplified implementation
        # You'll need to implement proper tokenization based on your training setup
        
        # Image processing
        transform = transforms.Compose([
            transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.NORMALIZE_MEAN, std=cfg.NORMALIZE_STD),
        ])
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0)
        except:
            image_tensor = torch.zeros(1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
        
        # Text processing
        text_tokens = self.text_tokenizer.encode_plus(
            text_description,
            add_special_tokens=True,
            max_length=cfg.MAX_TEXT_LEN,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Create batch (simplified)
        batch = {
            'image_tokens': image_tensor,
            'text_input_ids': text_tokens['input_ids'],
            'text_attention_mask': text_tokens['attention_mask'],
            'numerical_tokens': torch.zeros(1, cfg.NUM_QUANTITATIVE_FEATURES * cfg.NUMERICAL_BINS),
            'categorical_tokens': torch.zeros(1, cfg.NUM_CATEGORICAL_FEATURES * 10),
            'location_tokens': torch.zeros(1, cfg.NUM_LOCATION_FEATURES),
            'prices': torch.zeros(1)  # Dummy for inference
        }
        
        return {k: v.to(self.device) for k, v in batch.items()}

def main():
    # Example usage
    predictor = HousingPredictor('checkpoints/best_model.pth')
    
    # Example prediction
    prediction = predictor.predict(
        image_path='path/to/house_image.jpg',
        text_description='Beautiful modern home with 3 bedrooms and 2 bathrooms',
        numerical_features={'sq_ft': 2000, 'beds': 3, 'baths': 2, 'year_built': 2010},
        categorical_features={'neighborhood': 'Downtown', 'property_type': 'Single Family'},
        location_features={'latitude': 40.7128, 'longitude': -74.0060}
    )
    
    print(f"Predicted price: ${prediction:,.2f}")

if __name__ == "__main__":
    main()
'''
    
    with open(output_path, 'w') as f:
        f.write(inference_code)
    
    print(f"Inference script created: {output_path}")

def export_model_for_production(model: torch.nn.Module, save_path: str):
    """Export model for production deployment"""
    # Save model in TorchScript format
    model.eval()
    example_input = {
        'image_tokens': torch.randn(1, cfg.MAX_IMAGE_PATCHES, 3, cfg.PATCH_SIZE, cfg.PATCH_SIZE),
        'text_input_ids': torch.randint(0, 1000, (1, cfg.MAX_TEXT_LEN)),
        'text_attention_mask': torch.ones(1, cfg.MAX_TEXT_LEN),
        'numerical_tokens': torch.randn(1, cfg.NUM_QUANTITATIVE_FEATURES * cfg.NUMERICAL_BINS),
        'categorical_tokens': torch.randn(1, cfg.NUM_CATEGORICAL_FEATURES * 10),
        'location_tokens': torch.randn(1, cfg.NUM_LOCATION_FEATURES),
        'prices': torch.zeros(1)
    }
    
    try:
        traced_model = torch.jit.trace(model, example_input)
        traced_model.save(f"{save_path}_traced.pt")
        print(f"Traced model saved to {save_path}_traced.pt")
    except Exception as e:
        print(f"Failed to trace model: {e}")
        # Save regular model
        torch.save(model.state_dict(), f"{save_path}.pth")
        print(f"Regular model saved to {save_path}.pth")