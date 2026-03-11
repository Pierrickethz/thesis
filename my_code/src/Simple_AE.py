import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os

class SimpleAirfoilAE(nn.Module):
    def __init__(self, input_dim=384, latent_dim=3):
        super(SimpleAirfoilAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim) 
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, input_dim),
            nn.Tanh() 
        )

    def encode(self, x):
        x_flat = x.view(x.size(0), -1)
        return self.encoder(x_flat)

    def decode_z(self, z, **kwargs):
        batch_size = z.size(0)
        reconstructed_flat = self.decoder(z)
        # Wir nehmen 2 Kanäle an (x, y)
        return reconstructed_flat.view(batch_size, 2, -1), None

    def forward(self, x):
        z = self.encode(x)
        return self.decode_z(z)[0]

def train_model(model, data_np, epochs=50, batch_size=32, lr=1e-3, device='cpu'):
    """
    Hilfsfunktion zum Pretraining des AE innerhalb der .py Datei
    """
    model.to(device)
    model.train()
    
    # Daten vorbereiten
    x_tensor = torch.from_numpy(data_np).float()
    dataset = TensorDataset(x_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    print(f"Starte AE Pretraining für {epochs} Epochen...")
    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            img = batch[0].to(device)
            recon = model(img)
            loss = criterion(recon, img)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(loader):.6f}")
    
    model.eval()
    print("Pretraining abgeschlossen.")
    return model

def load_model(model_path=None, input_dim=384, latent_dim=4, device='cpu'):
    model = SimpleAirfoilAE(input_dim=input_dim, latent_dim=latent_dim)
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    return model