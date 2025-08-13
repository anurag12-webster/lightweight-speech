import torch
import torch.nn as nn
import torch.nn.functional as F

class AudioCodec(nn.Module):
    def __init__(self, codebook_size=8192, dim=256):
        super().__init__()
        self.codebook_size = codebook_size
        self.dim = dim

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 5, stride=2, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, dim, 3, padding=1),
        )

        self.codebook = nn.Embedding(codebook_size, dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(dim, 256, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.ConvTranspose1d(256, 128, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.ConvTranspose1d(128, 64, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, 7, stride=2, padding=3, output_padding=1),
            nn.Tanh()  # Audio value between -1 and 1
        )

    def encode(self, audio):
        return self.encoder(audio)
    
    def quantize(self, hidden):
        batch_size, dim, time_steps = hidden.shape
        hidden_flat = hidden.permute(0, 2, 1).reshape(-1, dim)
        distances = torch.cdist(hidden_flat, self.codebook.weight)
        token_ids = torch.argmin(distances, dim=1)

        quantized_flat = self.codebook(token_ids)
        quantized = quantized_flat.reshape(batch_size, time_steps, dim).permute(0, 2, 1)
        
        quantized = hidden + (quantized - hidden).detach()
        return quantized, token_ids.reshape(batch_size, time_steps)
    
    def decode(self, quantized):
        return self.decoder(quantized)
    
    def forward(self, audio):
        hidden = self.encode(audio)
        
        quantized, token_ids = self.quantize(hidden)
        reconstructed = self.decode(quantized)
        
        return {
            'reconstructed_audio': reconstructed,
            'token_ids': token_ids,
            'hidden': hidden,
            'quantized': quantized
        }
    def audio_to_tokens(self,audio):
        with torch.no_grad():
            hidden = self.encode(audio)
            _, token_ids = self.quantize(hidden)
            return token_ids
    
    def tokens_to_audio(self, token_ids):
        with torch.no_grad():
            quantized = self.codebook(token_ids)
            quantized = quantized.permute(0, 2, 1)  # Reshape for decoder
            audio = self.decode(quantized)
            return audio

# test the codec first 
