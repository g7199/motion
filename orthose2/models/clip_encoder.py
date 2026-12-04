"""
CLIP Text Encoder for MoMask.

Wraps OpenAI CLIP ViT-B/32 to encode text descriptions into 512-dim vectors.
The encoder is frozen during training (no gradient updates).

Usage:
    conda run -n mdm python text_to_motion/models/clip_encoder.py
"""

import torch
import torch.nn as nn
from typing import Union


class CLIPTextEncoder(nn.Module):
    """
    CLIP ViT-B/32 text encoder wrapper.
    
    Encodes text descriptions into 512-dimensional vectors.
    The model is frozen (eval mode, no gradients).
    
    Args:
        device: torch device (default: cuda if available)
        max_text_len: maximum number of tokens (default: 77, CLIP's limit)
    """
    
    def __init__(self, device: str = None, max_text_len: int = 77):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_text_len = max_text_len
        self.latent_dim = 512  # CLIP ViT-B/32 output dimension
        
        # Lazy loading to avoid import overhead
        self._clip_model = None
        self._tokenizer = None
    
    def _load_clip(self):
        """Lazy load CLIP model on first use."""
        if self._clip_model is not None:
            return
        
        import clip
        
        self._clip_model, _ = clip.load("ViT-B/32", device=self.device, jit=False)
        self._clip_model.eval()
        
        # Freeze all parameters
        for param in self._clip_model.parameters():
            param.requires_grad = False
        
        self._tokenizer = clip.tokenize
        print(f"[CLIPTextEncoder] Loaded ViT-B/32 on {self.device}")
    
    @torch.no_grad()
    def encode(self, texts: Union[str, list[str]]) -> torch.Tensor:
        """
        Encode text(s) into CLIP embeddings.

        Returns:
            torch.Tensor: (B, 512) normalized text embeddings (CLS token)
        """
        self._load_clip()
        if isinstance(texts, str):
            texts = [texts]
        tokens = self._tokenizer(texts, truncate=True).to(self.device)
        text_features = self._clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.float()  # (B, 512)

    @torch.no_grad()
    def encode_tokens(self, texts: Union[str, list[str]]) -> torch.Tensor:
        """
        Encode text(s) into full CLIP token sequence (MDM-style).

        Returns:
            torch.Tensor: (B, 77, 512) per-token features after ln_final
        """
        self._load_clip()
        if isinstance(texts, str):
            texts = [texts]
        m = self._clip_model
        tokens = self._tokenizer(texts, truncate=True).to(self.device)  # (B, 77)

        x = m.token_embedding(tokens).type(m.dtype)  # (B, 77, 512)
        x = x + m.positional_embedding.type(m.dtype)
        x = x.permute(1, 0, 2)                        # (77, B, 512)
        x = m.transformer(x)
        x = x.permute(1, 0, 2)                        # (B, 77, 512)
        x = m.ln_final(x).float()                     # (B, 77, 512)
        return x

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        device_str = str(device)
        self.device = device_str
        if self._clip_model is not None:
            self._clip_model = self._clip_model.to(device)
        return self

    def forward(self, texts: Union[str, list[str]]) -> torch.Tensor:
        """Forward pass (alias for encode, returns CLS token)."""
        return self.encode(texts)
    
    def get_text_embedding_dim(self) -> int:
        """Return the output dimension of text embeddings."""
        return self.latent_dim


def test_clip_encoder():
    """Test CLIP encoder functionality."""
    encoder = CLIPTextEncoder()
    
    # Test single text
    text = "a person walks forward slowly"
    embedding = encoder.encode(text)
    print(f"Single text embedding shape: {embedding.shape}")  # (1, 512)
    assert embedding.shape == (1, 512), f"Expected (1, 512), got {embedding.shape}"
    
    # Test batch
    texts = [
        "a person walks forward",
        "someone is running fast",
        "a man jumps up and lands",
    ]
    embeddings = encoder.encode(texts)
    print(f"Batch embedding shape: {embeddings.shape}")  # (3, 512)
    assert embeddings.shape == (3, 512), f"Expected (3, 512), got {embeddings.shape}"
    
    # Verify normalization
    norms = embeddings.norm(dim=-1)
    print(f"Embedding norms: {norms}")
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Embeddings not normalized"
    
    print("\n✅ All CLIP encoder tests passed!")


if __name__ == "__main__":
    test_clip_encoder()
