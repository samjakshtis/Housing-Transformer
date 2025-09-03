# 🏠 Multimodal Housing Transformer

A sophisticated multimodal transformer model for housing price prediction that processes different data variants with specialized tokenization strategies and combines them through cross-modal attention mechanisms.

## 🎯 Overview

This project implements a state-of-the-art multimodal transformer architecture specifically designed for housing price prediction. The model processes multiple data modalities:

- **Images**: House photos processed through ResNet50 + patch-based tokenization
- **Text**: Property descriptions using BERT tokenization
- **Numerical**: Features like square footage, bedrooms, bathrooms using discretization
- **Categorical**: Property types, neighborhoods, conditions using one-hot encoding
- **Location**: Latitude/longitude coordinates

Each modality is tokenized differently and then fused through cross-modal attention mechanisms for accurate price prediction.

## 🏗️ Architecture

### Modality-Specific Tokenization

1. **Image Tokenization**:

   - Vit (vision tranformer) backbone for feature extraction
   - Patch-based processing (16x16 patches)
   - Vision Transformer-style tokenization

2. **Text Tokenization**:

   - BERT-based tokenization
   - Maximum sequence length: 256 tokens
   - Special tokens for property descriptions

3. **Numerical Tokenization**:

   - StandardScaler normalization
   - Discretization into 50 bins
   - One-hot encoding for transformer compatibility

4. **Categorical Tokenization**:

   - Label encoding + one-hot encoding
   - Handles unseen categories gracefully

5. **Location Tokenization**:
   - Coordinate normalization
   - Simple MLP processing

### Cross-Modal Fusion

- **Self-Attention**: Within each modality
- **Cross-Modal Attention**: Between different modalities
- **Modality Embeddings**: Learnable embeddings for each modality type
- **Hierarchical Fusion**: Progressive combination of modalities

## 📊 Features

- ✅ **Multi-Modal Processing**: Handles 5 different data types
- ✅ **Specialized Tokenization**: Each modality has optimal tokenization
- ✅ **Cross-Modal Attention**: Advanced fusion mechanisms
- ✅ **Auxiliary Tasks**: Predicts bedrooms, bathrooms, property type
- ✅ **Comprehensive Metrics**: RMSE, MAE, R², percentage error
- ✅ **Production Ready**: Includes inference scripts and model export
- ✅ **Visualization Tools**: Training curves, prediction analysis
- ✅ **Modality Analysis**: Ablation studies for importance analysis

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Housing-Transformer

# Install dependencies
pip install torch torchvision transformers
pip install pandas numpy scikit-learn matplotlib tqdm
pip install wandb  # Optional for experiment tracking
```

### Basic Usage

```python
# Run training with sample data
python main.py
```

The script will:

1. Create sample data if none exists
2. Initialize the multimodal transformer
3. Train the model with cross-modal attention
4. Save checkpoints and visualizations

### Custom Data Format

Your CSV should include these columns:

```csv
id,price,sq_ft,beds,baths,year_built,lot_size,price_per_sqft,days_on_market,zip_code,neighborhood,property_type,condition,style,heating_type,latitude,longitude,text_description,image_paths
1,450000,2000,3,2.5,2010,5000,225,45,12345,Downtown,Single Family,Good,Modern,Forced Air,40.7128,-74.0060,"Beautiful modern home...",house1.jpg
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model Architecture
HIDDEN_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 6

# Fusion Strategy
FUSION_STRATEGY = 'cross_attention'  # 'concat', 'attention', 'cross_attention'

# Training Parameters
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
```

## 📈 Training

### Training Process

1. **Data Loading**: Multi-modal data with specialized tokenization
2. **Modality Encoding**: Each modality processed separately
3. **Self-Attention**: Within-modality attention
4. **Cross-Modal Attention**: Between-modality fusion
5. **Price Prediction**: Final regression output
6. **Auxiliary Tasks**: Additional predictions for regularization

### Monitoring

The training provides:

- Real-time progress bars
- Comprehensive metrics (RMSE, MAE, R²)
- Training curves visualization
- Modality importance analysis
- Wandb integration (optional)

## 🔍 Model Analysis

### Modality Importance

```python
from utils import analyze_modality_importance

importance = analyze_modality_importance(model, val_loader, device)
print("Modality Importance:")
for modality, score in importance.items():
    print(f"{modality}: {score:.2f}%")
```

### Prediction Visualization

```python
from utils import visualize_predictions

visualize_predictions(model, val_loader, device, num_samples=50)
```

## 🎯 Inference

### Standalone Inference

```python
from inference import HousingPredictor

predictor = HousingPredictor('checkpoints/best_model.pth')

prediction = predictor.predict(
    image_path='house_photo.jpg',
    text_description='Beautiful 3-bedroom home with modern amenities',
    numerical_features={'sq_ft': 2000, 'beds': 3, 'baths': 2},
    categorical_features={'neighborhood': 'Downtown', 'property_type': 'Single Family'},
    location_features={'latitude': 40.7128, 'longitude': -74.0060}
)

print(f"Predicted price: ${prediction:,.2f}")
```

## 📁 Project Structure

```
Housing-Transformer/
├── config.py              # Configuration settings
├── dataset.py             # Multi-modal dataset and tokenizers
├── model.py               # Multimodal transformer architecture
├── main.py                # Training script
├── utils.py               # Utility functions
├── inference.py           # Inference script (generated)
├── data/                  # Data directory
│   ├── listings.csv       # Housing data
│   └── images/            # House photos
├── checkpoints/           # Model checkpoints
└── README.md             # This file
```

## 🧪 Experiments

### Fusion Strategies

The model supports different fusion strategies:

1. **Concatenation**: Simple concatenation of modality features
2. **Attention**: Basic attention mechanism
3. **Cross-Attention**: Advanced cross-modal attention (default)

### Ablation Studies

Run modality importance analysis to understand which data types contribute most to predictions:

```python
# This will show the performance impact of removing each modality
importance = analyze_modality_importance(model, val_loader, device)
```

## 📊 Performance Metrics

The model tracks multiple metrics:

- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **Percentage Error**: Mean and median percentage errors
- **Modality Importance**: Impact of each modality on performance

## 🔧 Advanced Usage

### Custom Modalities

Add new modalities by extending the `ModalityEncoder` class:

```python
class CustomModalityEncoder(ModalityEncoder):
    def _build_custom_encoder(self, input_dim, hidden_dim, output_dim):
        # Your custom encoder here
        return nn.Sequential(...)
```

### Production Deployment

Export the model for production:

```python
from utils import export_model_for_production

export_model_for_production(model, 'production_model')
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- BERT and Transformers for text processing
- ResNet for image feature extraction
- PyTorch for the deep learning framework
- The housing prediction research community

## 📞 Support

For questions or issues:

1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed information

---

**Happy House Hunting with AI! 🏠✨**
