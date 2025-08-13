from models.audio_codec import AudioCodec
import torch

codec = AudioCodec(codebook_size=8192, dim=256)
fake_audio = torch.randn(1, 1, 24000)  
    
print(f"Input audio shape: {fake_audio.shape}")

result = codec(fake_audio)
    
print(f"Token IDs shape: {result['token_ids'].shape}")
print(f"Reconstructed audio shape: {result['reconstructed_audio'].shape}")