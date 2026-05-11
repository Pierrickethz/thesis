from pathlib import Path

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def sobel_edges(x):
    """
    x: Tensor (N, 1, H, W)
    returns: Tensor (N, 1, H, W)
    """
    sobel_x = torch.tensor(
        [[[-1, 0, 1],
          [-2, 0, 2],
          [-1, 0, 1]]],
        dtype=torch.float32,
        device=x.device,
    ).unsqueeze(0)

    sobel_y = torch.tensor(
        [[[-1, -2, -1],
          [ 0,  0,  0],
          [ 1,  2,  1]]],
        dtype=torch.float32,
        device=x.device,
    ).unsqueeze(0)

    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)

    edges = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    # normalize edge values to [0, 1]
    edges = edges / (edges.amax(dim=(2, 3), keepdim=True) + 1e-8)

    return edges


def load_data():
    base_dir = Path(__file__).resolve().parent

    train_data = np.load(base_dir / "train_data.npz")["data"]
    test_data_input = np.load(base_dir / "test_data.npz")["data"]

    train_data = torch.tensor(train_data, dtype=torch.float32) / 255.0
    test_data_input = torch.tensor(test_data_input, dtype=torch.float32) / 255.0

    train_data_label = train_data.clone()

    train_masked = train_data.clone()
    train_masked[:, :, 10:18, 10:18] = 0

    test_masked = test_data_input.clone()

    train_edges = sobel_edges(train_masked)
    test_edges = sobel_edges(test_masked)

    train_data_input = torch.cat([train_masked, train_edges], dim=1)
    test_data_input_2ch = torch.cat([test_masked, test_edges], dim=1)

    Path("train_image_output").mkdir(exist_ok=True)

    for i in tqdm(range(20), desc="Plotting train images"):
        plt.subplot(1, 3, 1)
        plt.imshow(train_masked[i].squeeze(), cmap="gray")
        plt.title("Masked Input")

        plt.subplot(1, 3, 2)
        plt.imshow(train_edges[i].squeeze(), cmap="gray")
        plt.title("Edges")

        plt.subplot(1, 3, 3)
        plt.imshow(train_data_label[i].squeeze(), cmap="gray")
        plt.title("Label")

        plt.savefig(f"train_image_output/image_{i}.png")
        plt.close()

    return train_data_input, train_data_label, test_data_input_2ch, test_masked


class Model(nn.Module):
    """
    Small U-Net with 2 input channels:
    channel 1 = masked image
    channel 2 = Sobel edge map

    Output:
    channel 1 = reconstructed grayscale image
    """

    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)

        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)

        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)

        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(d1)


def masked_mse_loss(output, target):
    return F.mse_loss(
        output[:, :, 10:18, 10:18],
        target[:, :, 10:18, 10:18],
    )


def training(train_data_input, train_data_label):
    model = Model().to(device)

    batch_size = 128
    n_epochs = 200
    patience = 20
    min_delta = 1e-6

    dataset = TensorDataset(train_data_input, train_data_label)

    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(0),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=7,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(n_epochs):
        model.train()
        train_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}", leave=False):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            output = model(x)
            loss = masked_mse_loss(output, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.shape[0]

        train_loss /= train_size

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                output = model(x)
                loss = masked_mse_loss(output, y)

                val_loss += loss.item() * x.shape[0]

        val_loss /= val_size
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch+1:03d}/{n_epochs} | "
            f"train loss: {train_loss:.6f} | "
            f"val loss: {val_loss:.6f} | "
            f"lr: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping after epoch {epoch+1}. "
                f"Best val loss: {best_val_loss:.6f}"
            )
            break

    model.load_state_dict(torch.load("best_model.pt", map_location=device))
    return model


def keep_known_pixels(output, original_masked_input):
    result = original_masked_input.clone()
    result[:, :, 10:18, 10:18] = output[:, :, 10:18, 10:18]
    return result


def testing(model, test_data_input_2ch, test_masked):
    model.eval()
    model.to(device)

    test_outputs = []
    batch_size = 256

    with torch.no_grad():
        for i in tqdm(
            range(0, test_data_input_2ch.shape[0], batch_size),
            desc="Predicting test output",
        ):
            x = test_data_input_2ch[i:i + batch_size].to(device)
            original_masked = test_masked[i:i + batch_size].to(device)

            output = model(x)
            output = keep_known_pixels(output, original_masked)

            test_outputs.append(output.cpu())

    test_data_output = torch.cat(test_outputs)

    assert test_data_output.shape == test_masked.shape, (
        f"Expected shape {test_masked.shape}, "
        f"but got {test_data_output.shape}."
    )

    test_data_output_np = test_data_output.numpy()
    test_data_output_np = test_data_output_np * 255.0

    save_data_clipped = np.clip(test_data_output_np, 0, 255)
    save_data_uint8 = save_data_clipped.astype(np.uint8)

    save_data = np.zeros_like(save_data_uint8)
    save_data[:, :, 10:18, 10:18] = save_data_uint8[:, :, 10:18, 10:18]

    np.savez_compressed(
        "submit_this_test_data_output.npz",
        data=save_data,
    )

    Path("test_image_output").mkdir(exist_ok=True)

    for i in tqdm(range(20), desc="Plotting test images"):
        plt.subplot(1, 3, 1)
        plt.imshow(test_masked[i].squeeze().cpu().numpy(), cmap="gray")
        plt.title("Test Input")

        plt.subplot(1, 3, 2)
        plt.imshow(test_data_input_2ch[i, 1].cpu().numpy(), cmap="gray")
        plt.title("Edges")

        plt.subplot(1, 3, 3)
        plt.imshow(test_data_output[i].squeeze().cpu().numpy(), cmap="gray")
        plt.title("Output")

        plt.savefig(f"test_image_output/image_{i}.png")
        plt.close()


def main():
    seed = 0

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train_data_input, train_data_label, test_data_input_2ch, test_masked = load_data()

    model = training(train_data_input, train_data_label)

    testing(model, test_data_input_2ch, test_masked)


if __name__ == "__main__":
    main()