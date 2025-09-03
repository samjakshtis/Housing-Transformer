# dataset.py
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
from transformers import AutoTokenizer
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import json
from typing import Dict, List, Tuple, Optional

from config import cfg

class ModalityTokenizer:
    """Specialized tokenizer for different data modalities"""
    
    def __init__(self):
        self.text_tokenizer = AutoTokenizer.from_pretrained(cfg.BERT_MODEL_NAME)
        self.numerical_scaler = StandardScaler()
        self.categorical_encoders = {}
        self.location_scaler = StandardScaler()
        
    def fit(self, data_df: pd.DataFrame):
        """Fit all tokenizers on training data"""
        # Fit numerical scaler
        numerical_cols = ['sq_ft', 'beds', 'baths', 'year_built', 'lot_size', 
                         'price_per_sqft', 'days_on_market', 'zip_code']
        self.numerical_scaler.fit(data_df[numerical_cols].fillna(0))
        
        # Fit categorical encoders
        categorical_cols = ['neighborhood', 'property_type', 'condition', 
                           'style', 'heating_type']
        for col in categorical_cols:
            if col in data_df.columns:
                le = LabelEncoder()
                le.fit(data_df[col].fillna('Unknown').astype(str))
                self.categorical_encoders[col] = le
        
        # Fit location scaler
        location_cols = ['latitude', 'longitude']
        if all(col in data_df.columns for col in location_cols):
            self.location_scaler.fit(data_df[location_cols].fillna(0))
    
    def tokenize_text(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenize text description"""
        return self.text_tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=cfg.MAX_TEXT_LEN,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
    
    def tokenize_numerical(self, numerical_features: List[float]) -> torch.Tensor:
        """Tokenize numerical features using discretization"""
        # Normalize first
        normalized = self.numerical_scaler.transform([numerical_features])
        
        # Discretize into bins
        bins = np.linspace(-3, 3, cfg.NUMERICAL_BINS)
        discretized = np.digitize(normalized[0], bins)
        
        # Convert to one-hot encoding
        one_hot = np.zeros((len(discretized), cfg.NUMERICAL_BINS))
        for i, val in enumerate(discretized):
            if val < cfg.NUMERICAL_BINS:
                one_hot[i, val] = 1
        
        return torch.tensor(one_hot, dtype=torch.float32)
    
    def tokenize_categorical(self, categorical_features: Dict[str, str]) -> torch.Tensor:
        """Tokenize categorical features"""
        encoded_features = []
        
        for col, encoder in self.categorical_encoders.items():
            if col in categorical_features:
                try:
                    encoded = encoder.transform([categorical_features[col]])
                    # One-hot encode
                    one_hot = np.zeros(len(encoder.classes_))
                    one_hot[encoded[0]] = 1
                    encoded_features.extend(one_hot)
                except:
                    # Handle unseen categories
                    encoded_features.extend([0] * len(encoder.classes_))
            else:
                encoded_features.extend([0] * len(encoder.classes_))
        
        return torch.tensor(encoded_features, dtype=torch.float32)
    
    def tokenize_location(self, lat: float, lon: float) -> torch.Tensor:
        """Tokenize location data"""
        if hasattr(self, 'location_scaler'):
            normalized = self.location_scaler.transform([[lat, lon]])
            return torch.tensor(normalized[0], dtype=torch.float32)
        return torch.tensor([lat, lon], dtype=torch.float32)

class ImageTokenizer:
    """Specialized tokenizer for image data"""
    
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.NORMALIZE_MEAN, std=cfg.NORMALIZE_STD),
        ])
        
        if cfg.USE_AUGMENTATION:
            self.train_transform = transforms.Compose([
                transforms.Resize((cfg.IMAGE_SIZE + 32, cfg.IMAGE_SIZE + 32)),
                transforms.RandomCrop(cfg.IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg.NORMALIZE_MEAN, std=cfg.NORMALIZE_STD),
            ])
        else:
            self.train_transform = self.transform
    
    def tokenize_image(self, image_path: str, is_training: bool = False) -> torch.Tensor:
        """Tokenize image into patches"""
        try:
            image = Image.open(image_path).convert('RGB')
            transform = self.train_transform if is_training else self.transform
            image_tensor = transform(image)
            
            # Convert to patches (simplified version)
            # In practice, you might use a Vision Transformer or similar
            patches = self._extract_patches(image_tensor)
            return patches
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return torch.zeros(cfg.MAX_IMAGE_PATCHES, 3, cfg.PATCH_SIZE, cfg.PATCH_SIZE)
    
    def _extract_patches(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Extract patches from image tensor"""
        # Simple patch extraction - in practice use Vision Transformer
        B, C, H, W = image_tensor.shape
        patch_size = cfg.PATCH_SIZE
        
        patches = []
        for i in range(0, H, patch_size):
            for j in range(0, W, patch_size):
                if i + patch_size <= H and j + patch_size <= W:
                    patch = image_tensor[:, :, i:i+patch_size, j:j+patch_size]
                    patches.append(patch)
        
        # Pad or truncate to fixed number of patches
        if len(patches) < cfg.MAX_IMAGE_PATCHES:
            # Pad with zero patches
            for _ in range(cfg.MAX_IMAGE_PATCHES - len(patches)):
                patches.append(torch.zeros_like(patches[0]))
        else:
            # Truncate
            patches = patches[:cfg.MAX_IMAGE_PATCHES]
        
        return torch.stack(patches, dim=0)  # [num_patches, C, patch_size, patch_size]

class MultimodalHousingDataset(Dataset):
    """Enhanced dataset supporting multiple modalities with specialized tokenization"""
    
    def __init__(self, listings_csv_path: str, image_dir: str, tokenizer: ModalityTokenizer, 
                 image_tokenizer: ImageTokenizer, is_training: bool = True):
        self.data_df = pd.read_csv(listings_csv_path)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.image_tokenizer = image_tokenizer
        self.is_training = is_training
        
        # Define expected columns
        self.numerical_cols = ['sq_ft', 'beds', 'baths', 'year_built', 'lot_size', 
                              'price_per_sqft', 'days_on_market', 'zip_code']
        self.categorical_cols = ['neighborhood', 'property_type', 'condition', 
                                'style', 'heating_type']
        self.location_cols = ['latitude', 'longitude']
        
        # Fill missing values
        self._preprocess_data()
    
    def _preprocess_data(self):
        """Preprocess the dataset"""
        # Fill missing numerical values
        for col in self.numerical_cols:
            if col in self.data_df.columns:
                self.data_df[col] = self.data_df[col].fillna(self.data_df[col].median())
        
        # Fill missing categorical values
        for col in self.categorical_cols:
            if col in self.data_df.columns:
                self.data_df[col] = self.data_df[col].fillna('Unknown')
        
        # Fill missing location values
        for col in self.location_cols:
            if col in self.data_df.columns:
                self.data_df[col] = self.data_df[col].fillna(0)
    
    def __len__(self):
        return len(self.data_df)
    
    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        
        # 1. Image Modality
        image_tokens = self._get_image_tokens(row)
        
        # 2. Text Modality
        text_tokens = self._get_text_tokens(row)
        
        # 3. Numerical Modality
        numerical_tokens = self._get_numerical_tokens(row)
        
        # 4. Categorical Modality
        categorical_tokens = self._get_categorical_tokens(row)
        
        # 5. Location Modality
        location_tokens = self._get_location_tokens(row)
        
        # 6. Target
        price = torch.tensor(row['price'], dtype=torch.float32)
        
        return {
            'image_tokens': image_tokens,
            'text_tokens': text_tokens,
            'numerical_tokens': numerical_tokens,
            'categorical_tokens': categorical_tokens,
            'location_tokens': location_tokens,
            'price': price,
            'house_id': row.get('id', idx)
        }
    
    def _get_image_tokens(self, row) -> torch.Tensor:
        """Extract and tokenize image data"""
        if 'image_paths' in row and pd.notna(row['image_paths']):
            image_filenames = str(row['image_paths']).split(',')
            image_path = os.path.join(self.image_dir, image_filenames[0].strip())
        else:
            # Use a default image or placeholder
            image_path = os.path.join(self.image_dir, 'default.jpg')
        
        return self.image_tokenizer.tokenize_image(image_path, self.is_training)
    
    def _get_text_tokens(self, row) -> Dict[str, torch.Tensor]:
        """Extract and tokenize text data"""
        text_description = str(row.get('text_description', ''))
        if not text_description or text_description == 'nan':
            text_description = "No description available"
        
        return self.tokenizer.tokenize_text(text_description)
    
    def _get_numerical_tokens(self, row) -> torch.Tensor:
        """Extract and tokenize numerical features"""
        numerical_features = []
        for col in self.numerical_cols:
            if col in row:
                numerical_features.append(float(row[col]))
            else:
                numerical_features.append(0.0)
        
        return self.tokenizer.tokenize_numerical(numerical_features)
    
    def _get_categorical_tokens(self, row) -> torch.Tensor:
        """Extract and tokenize categorical features"""
        categorical_features = {}
        for col in self.categorical_cols:
            if col in row:
                categorical_features[col] = str(row[col])
        
        return self.tokenizer.tokenize_categorical(categorical_features)
    
    def _get_location_tokens(self, row) -> torch.Tensor:
        """Extract and tokenize location features"""
        lat = float(row.get('latitude', 0))
        lon = float(row.get('longitude', 0))
        
        return self.tokenizer.tokenize_location(lat, lon)

def get_dataloaders(cfg):
    """Create train and validation dataloaders with multimodal support"""
    
    # Initialize tokenizers
    modality_tokenizer = ModalityTokenizer()
    image_tokenizer = ImageTokenizer()
    
    # Load data and fit tokenizers
    data_df = pd.read_csv(cfg.LISTINGS_CSV)
    modality_tokenizer.fit(data_df)
    
    # Create datasets
    train_dataset = MultimodalHousingDataset(
        listings_csv_path=cfg.LISTINGS_CSV,
        image_dir=cfg.IMAGE_DIR,
        tokenizer=modality_tokenizer,
        image_tokenizer=image_tokenizer,
        is_training=True
    )
    
    val_dataset = MultimodalHousingDataset(
        listings_csv_path=cfg.LISTINGS_CSV,
        image_dir=cfg.IMAGE_DIR,
        tokenizer=modality_tokenizer,
        image_tokenizer=image_tokenizer,
        is_training=False
    )
    
    # Split datasets
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=True, 
        num_workers=4,
        collate_fn=collate_multimodal_batch
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=False, 
        num_workers=4,
        collate_fn=collate_multimodal_batch
    )
    
    return train_loader, val_loader, modality_tokenizer, image_tokenizer

def collate_multimodal_batch(batch):
    """Custom collate function for multimodal data"""
    # Separate different modalities
    image_tokens = torch.stack([item['image_tokens'] for item in batch])
    text_input_ids = torch.stack([item['text_tokens']['input_ids'].squeeze(0) for item in batch])
    text_attention_mask = torch.stack([item['text_tokens']['attention_mask'].squeeze(0) for item in batch])
    numerical_tokens = torch.stack([item['numerical_tokens'] for item in batch])
    categorical_tokens = torch.stack([item['categorical_tokens'] for item in batch])
    location_tokens = torch.stack([item['location_tokens'] for item in batch])
    prices = torch.stack([item['price'] for item in batch])
    house_ids = [item['house_id'] for item in batch]
    
    return {
        'image_tokens': image_tokens,
        'text_input_ids': text_input_ids,
        'text_attention_mask': text_attention_mask,
        'numerical_tokens': numerical_tokens,
        'categorical_tokens': categorical_tokens,
        'location_tokens': location_tokens,
        'prices': prices,
        'house_ids': house_ids
    }