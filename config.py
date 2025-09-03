# config.py
import os
import torch

class Config:
    # Data Paths
    DATA_DIR = 'data'
    IMAGE_DIR = os.path.join(DATA_DIR, 'images')
    LISTINGS_CSV = os.path.join(DATA_DIR, 'listings.csv') 

    # Model Architecture
    HIDDEN_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 6
    DROPOUT = 0.1
    
    # Modality-specific embedding dimensions
    IMAGE_EMBEDDING_DIM = 512 
    TEXT_EMBEDDING_DIM = 768 
    NUMERICAL_EMBEDDING_DIM = 128
    LOCATION_EMBEDDING_DIM = 128
    CATEGORICAL_EMBEDDING_DIM = 64
    
    # Feature dimensions
    NUM_QUANTITATIVE_FEATURES = 8  # sq_ft, beds, baths, year_built, lot_size, price_per_sqft, days_on_market, etc.
    NUM_CATEGORICAL_FEATURES = 5   # neighborhood, property_type, condition, etc.
    NUM_LOCATION_FEATURES = 2      # latitude, longitude
    
    # Tokenization settings
    MAX_TEXT_LEN = 256
    MAX_IMAGE_PATCHES = 196  # 14x14 patches for 224x224 images
    NUMERICAL_BINS = 50      # For discretizing numerical features
    
    # Model variants
    BERT_MODEL_NAME = 'bert-base-uncased'
    VISION_MODEL = 'vit'  # or 'vit', 'swin', 'resnet50'
    
    # Fusion Model
    OUTPUT_DIM = 1 
    FUSION_STRATEGY = 'cross_attention'  # 'concat', 'attention', 'cross_attention'

    # Training Hyperparameters
    BATCH_SIZE = 32  # Increased for GPU
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 20
    WARMUP_STEPS = 1000
    WEIGHT_DECAY = 0.01
    DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

    # Image Preprocessing
    IMAGE_SIZE = 224
    PATCH_SIZE = 16
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]

    # Data augmentation
    USE_AUGMENTATION = True
    MIXUP_ALPHA = 0.2
    
    # Loss weights for different modalities
    LOSS_WEIGHTS = {
        'price': 1.0,
        'auxiliary_tasks': 0.1
    }

# Instantiate config
cfg = Config()