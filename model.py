# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from transformers import AutoModel, AutoConfig
import math
from typing import Dict, List, Tuple, Optional

from config import cfg

class ModalityEmbedding(nn.Module):
    """Learnable embeddings for different modalities"""
    
    def __init__(self, num_modalities: int, embedding_dim: int):
        super().__init__()
        self.modality_embeddings = nn.Embedding(num_modalities, embedding_dim)
        self.modality_embeddings.weight.data.normal_(mean=0.0, std=0.02)
    
    def forward(self, modality_ids: torch.Tensor) -> torch.Tensor:
        return self.modality_embeddings(modality_ids)

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer sequences"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]

class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = query.size(0)
        
        # Linear transformations
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Output projection
        output = self.w_o(context)
        
        # Residual connection and layer normalization
        return self.layer_norm(output + query)

class ModalityEncoder(nn.Module):
    """Encoder for individual modalities"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, modality_type: str):
        super().__init__()
        self.modality_type = modality_type
        
        if modality_type == "image":
            # Vision Transformer or CNN-based encoder
            self.encoder = self._build_image_encoder(input_dim, hidden_dim, output_dim)
        elif modality_type == "text":
            # BERT-based encoder
            self.encoder = self._build_text_encoder(input_dim, hidden_dim, output_dim)
        elif modality_type == "numerical":
            # MLP-based encoder
            self.encoder = self._build_numerical_encoder(input_dim, hidden_dim, output_dim)
        elif modality_type == "categorical":
            # Embedding-based encoder
            self.encoder = self._build_categorical_encoder(input_dim, hidden_dim, output_dim)
        elif modality_type == "location":
            # Simple MLP for location
            self.encoder = self._build_location_encoder(input_dim, hidden_dim, output_dim)
        else:
            raise ValueError(f"Unknown modality type: {modality_type}")
    
    def _build_image_encoder(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
        """Build image encoder using ResNet + patch processing"""
        # Use ResNet as backbone
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        resnet.fc = nn.Identity()  # Remove final classification layer
        
        # Patch processing layers
        patch_processor = nn.Sequential(
            nn.Linear(2048, hidden_dim),  # ResNet50 output is 2048
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim, output_dim)
        )
        
        return nn.ModuleDict({
            'backbone': resnet,
            'patch_processor': patch_processor
        })
    
    def _build_text_encoder(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
        """Build text encoder using BERT"""
        bert_config = AutoConfig.from_pretrained(cfg.BERT_MODEL_NAME)
        bert = AutoModel.from_pretrained(cfg.BERT_MODEL_NAME, config=bert_config)
        
        # Projection layer to match output dimension
        projection = nn.Sequential(
            nn.Linear(bert_config.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim, output_dim)
        )
        
        return nn.ModuleDict({
            'bert': bert,
            'projection': projection
        })
    
    def _build_numerical_encoder(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
        """Build numerical encoder using MLP"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def _build_categorical_encoder(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
        """Build categorical encoder"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def _build_location_encoder(self, input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
        """Build location encoder"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.modality_type == "image":
            # Process image patches
            batch_size, num_patches, c, h, w = x.shape
            x = x.view(batch_size * num_patches, c, h, w)
            features = self.encoder['backbone'](x)
            features = features.view(batch_size, num_patches, -1)
            return self.encoder['patch_processor'](features)
        
        elif self.modality_type == "text":
            # Process text tokens
            input_ids = kwargs.get('input_ids')
            attention_mask = kwargs.get('attention_mask')
            bert_output = self.encoder['bert'](input_ids=input_ids, attention_mask=attention_mask)
            # Use [CLS] token or mean pooling
            text_features = bert_output.last_hidden_state[:, 0, :]  # [CLS] token
            return self.encoder['projection'](text_features)
        
        else:
            # Process other modalities directly
            return self.encoder(x)

class MultimodalTransformer(nn.Module):
    """Main multimodal transformer model"""
    
    def __init__(self):
        super().__init__()
        
        # Modality encoders
        self.modality_encoders = nn.ModuleDict({
            'image': ModalityEncoder(
                input_dim=3 * cfg.PATCH_SIZE * cfg.PATCH_SIZE,  # RGB patches
                hidden_dim=cfg.HIDDEN_DIM,
                output_dim=cfg.HIDDEN_DIM,
                modality_type='image'
            ),
            'text': ModalityEncoder(
                input_dim=cfg.TEXT_EMBEDDING_DIM,
                hidden_dim=cfg.HIDDEN_DIM,
                output_dim=cfg.HIDDEN_DIM,
                modality_type='text'
            ),
            'numerical': ModalityEncoder(
                input_dim=cfg.NUM_QUANTITATIVE_FEATURES * cfg.NUMERICAL_BINS,
                hidden_dim=cfg.HIDDEN_DIM,
                output_dim=cfg.HIDDEN_DIM,
                modality_type='numerical'
            ),
            'categorical': ModalityEncoder(
                input_dim=cfg.NUM_CATEGORICAL_FEATURES * 10,  # Approximate one-hot size
                hidden_dim=cfg.HIDDEN_DIM,
                output_dim=cfg.HIDDEN_DIM,
                modality_type='categorical'
            ),
            'location': ModalityEncoder(
                input_dim=cfg.NUM_LOCATION_FEATURES,
                hidden_dim=cfg.HIDDEN_DIM,
                output_dim=cfg.HIDDEN_DIM,
                modality_type='location'
            )
        })
        
        # Modality embeddings
        self.modality_embeddings = ModalityEmbedding(
            num_modalities=len(self.modality_encoders),
            embedding_dim=cfg.HIDDEN_DIM
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(cfg.HIDDEN_DIM)
        
        # Cross-modal attention layers
        self.cross_modal_attention_layers = nn.ModuleList([
            CrossModalAttention(cfg.HIDDEN_DIM, cfg.NUM_HEADS, cfg.DROPOUT)
            for _ in range(cfg.NUM_LAYERS)
        ])
        
        # Self-attention layers for each modality
        self.self_attention_layers = nn.ModuleDict({
            modality: nn.ModuleList([
                nn.MultiheadAttention(cfg.HIDDEN_DIM, cfg.NUM_HEADS, dropout=cfg.DROPOUT)
                for _ in range(cfg.NUM_LAYERS)
            ]) for modality in self.modality_encoders.keys()
        })
        
        # Feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM * 4),
                nn.ReLU(),
                nn.Dropout(cfg.DROPOUT),
                nn.Linear(cfg.HIDDEN_DIM * 4, cfg.HIDDEN_DIM)
            ) for _ in range(cfg.NUM_LAYERS)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(cfg.HIDDEN_DIM) for _ in range(cfg.NUM_LAYERS)
        ])
        
        # Fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(cfg.HIDDEN_DIM * len(self.modality_encoders), cfg.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.HIDDEN_DIM // 2, cfg.OUTPUT_DIM)
        )
        
        # Auxiliary prediction heads
        self.auxiliary_heads = nn.ModuleDict({
            'bedrooms': nn.Linear(cfg.HIDDEN_DIM, 10),  # 0-9 bedrooms
            'bathrooms': nn.Linear(cfg.HIDDEN_DIM, 10),  # 0-9 bathrooms
            'property_type': nn.Linear(cfg.HIDDEN_DIM, 20),  # Property types
        })
    
    def encode_modalities(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Encode each modality separately"""
        encoded_modalities = {}
        
        # Encode image modality
        if 'image_tokens' in batch:
            encoded_modalities['image'] = self.modality_encoders['image'](
                batch['image_tokens']
            )
        
        # Encode text modality
        if 'text_input_ids' in batch and 'text_attention_mask' in batch:
            encoded_modalities['text'] = self.modality_encoders['text'](
                batch['text_input_ids'],
                input_ids=batch['text_input_ids'],
                attention_mask=batch['text_attention_mask']
            )
        
        # Encode numerical modality
        if 'numerical_tokens' in batch:
            encoded_modalities['numerical'] = self.modality_encoders['numerical'](
                batch['numerical_tokens']
            )
        
        # Encode categorical modality
        if 'categorical_tokens' in batch:
            encoded_modalities['categorical'] = self.modality_encoders['categorical'](
                batch['categorical_tokens']
            )
        
        # Encode location modality
        if 'location_tokens' in batch:
            encoded_modalities['location'] = self.modality_encoders['location'](
                batch['location_tokens']
            )
        
        return encoded_modalities
    
    def apply_self_attention(self, modality_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply self-attention within each modality"""
        attended_features = {}
        
        for modality, features in modality_features.items():
            attended = features
            for layer_idx in range(cfg.NUM_LAYERS):
                # Self-attention
                attended, _ = self.self_attention_layers[modality][layer_idx](
                    attended, attended, attended
                )
                attended = self.layer_norms[layer_idx](attended + features)
                
                # Feed-forward
                ffn_out = self.ffn_layers[layer_idx](attended)
                attended = self.layer_norms[layer_idx](ffn_out + attended)
            
            attended_features[modality] = attended
        
        return attended_features
    
    def apply_cross_modal_attention(self, modality_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply cross-modal attention between modalities"""
        modalities = list(modality_features.keys())
        if len(modalities) < 2:
            return list(modality_features.values())[0]
        
        # Start with the first modality
        fused_features = modality_features[modalities[0]]
        
        # Apply cross-modal attention with other modalities
        for modality in modalities[1:]:
            fused_features = self.cross_modal_attention_layers[0](
                query=fused_features,
                key=modality_features[modality],
                value=modality_features[modality]
            )
        
        return fused_features
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass through the multimodal transformer"""
        
        # 1. Encode each modality
        modality_features = self.encode_modalities(batch)
        
        # 2. Add modality embeddings
        modality_ids = torch.arange(len(modality_features), device=batch['prices'].device)
        modality_embeds = self.modality_embeddings(modality_ids)
        
        for i, (modality, features) in enumerate(modality_features.items()):
            modality_features[modality] = features + modality_embeds[i].unsqueeze(0).unsqueeze(0)
        
        # 3. Apply self-attention within each modality
        attended_features = self.apply_self_attention(modality_features)
        
        # 4. Apply cross-modal attention
        if cfg.FUSION_STRATEGY == 'cross_attention':
            fused_features = self.apply_cross_modal_attention(attended_features)
        else:
            # Simple concatenation
            fused_features = torch.cat(list(attended_features.values()), dim=-1)
        
        # 5. Global pooling (if needed)
        if len(fused_features.shape) == 3:  # [batch, seq_len, hidden_dim]
            fused_features = fused_features.mean(dim=1)  # Global average pooling
        
        # 6. Final prediction
        price_prediction = self.fusion_layer(fused_features)
        
        # 7. Auxiliary predictions
        auxiliary_predictions = {}
        for task, head in self.auxiliary_heads.items():
            auxiliary_predictions[task] = head(fused_features)
        
        return {
            'price_prediction': price_prediction,
            'auxiliary_predictions': auxiliary_predictions,
            'modality_features': modality_features
        }

def create_model() -> MultimodalTransformer:
    """Create and return the multimodal transformer model"""
    model = MultimodalTransformer()
    
    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    
    model.apply(init_weights)
    
    return model