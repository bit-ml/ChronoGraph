from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# Variational Autoencoder (VAE)
# ============================
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        """
        Args:
            input_dim (int): Number of input features.
            latent_dim (int): Size of the latent space (dimension of z).
        """
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        self.mu_layer = nn.Linear(64, latent_dim)
        self.logvar_layer = nn.Linear(64, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, input_dim),
        )

    def encode(self, x):
        """
        Encode input into latent mean (mu) and log variance (logvar).
        Args:
            x (Tensor): Input batch of shape [batch_size, input_dim].
        Returns:
            mu (Tensor): Mean vector of latent space.
            logvar (Tensor): Log variance vector of latent space.
        """
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Sample a latent vector z using the reparameterization trick.
        z = mu + eps * std, where eps ~ N(0, I).
        Args:
            mu (Tensor): Mean vector.
            logvar (Tensor): Log variance vector.
        Returns:
            z (Tensor): Sampled latent vector.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        Decode a latent vector back into the original input space.
        Args:
            z (Tensor): Latent vector of shape [batch_size, latent_dim].
        Returns:
            x_recon (Tensor): Reconstructed input.
        """
        return self.decoder(z)

    def forward(self, x):
        """
        Complete forward pass through encoder, reparameterization, and decoder.
        Args:
            x (Tensor): Input batch.
        Returns:
            x_recon (Tensor): Reconstructed input.
            mu (Tensor): Latent mean.
            logvar (Tensor): Latent log variance.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


def vae_loss(x, x_recon, mu, logvar, beta=0.0):
    """
    Compute the VAE loss = Reconstruction loss + β * KL divergence.
    By default beta is set to 0.0, making the model behave as a normal autoencoder
    Args:
        x (Tensor): Original input.
        x_recon (Tensor): Reconstructed input.
        mu (Tensor): Mean of latent distribution.
        logvar (Tensor): Log variance of latent distribution.
        beta (float): Weight for KL divergence term (β-VAE variant).
    Returns:
        loss (Tensor): Combined scalar loss.
    """
    recon_loss = nn.MSELoss()(x_recon, x)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss


def train_vae(model, train_tensor, test_tensor, epochs=50, lr=1e-3, batch_size=128):
    """
    Train the VAE using ADAM.
    Args:
        model (nn.Module): VAE model.
        train_tensor (Tensor): Training data on GPU.
        test_tensor (Tensor): Validation/test data on GPU.
        epochs (int): Number of training epochs.
        lr (float): Learning rate.
        batch_size (int): Batch size for DataLoader.
    """
    train_dataset = TensorDataset(train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr/100)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            x = batch[0]
            x_recon, mu, logvar = model(x)
            loss = vae_loss(x, x_recon, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)

        epoch_loss /= len(train_loader.dataset)
        lr_sched.step()

        if epoch % 10 == 0:
            l, _, _ = eval_vae(model, test_tensor)
            print(f"Epoch {epoch}, Train Loss: {epoch_loss:.4f}, Val Loss: {l:.4f}")


def eval_vae(model, x):
    """
    Evaluate the trained VAE on test data.
    Computes reconstruction loss and identifies anomalies.
    Args:
        model (nn.Module): Trained VAE model.
        x (Tensor): Test data on GPU.
    Returns:
        val_loss (float): Validation loss.
        z_score (ndarray): Standardized residuals for each sample.
        preds (ndarray): Binary anomaly predictions (1 = anomaly).
    """
    model.eval()
    with torch.no_grad():
        x_recon, mu, logvar = model(x)
        residuals = (x - x_recon).mean(dim=1)
        z_score = (residuals - residuals.mean()) / (residuals.std() + 1e-6)
        preds = (z_score > 3).to(dtype=torch.int32)
        val_loss = vae_loss(x, x_recon, mu, logvar)

    return val_loss.item(), z_score.detach().cpu().numpy(), preds.detach().cpu().numpy()


def vae(data, train_percent):
    """
    Full VAE workflow:
    Splits data into train/test sets, compiles and trains the model, and evaluates performance.
    Args:
        data (ndarray): Input data, shape [features, samples].
        train_percent (float): Fraction of samples used for training (0 < train_percent < 1).
    Returns:
        tuple: (validation_loss, z_scores, predictions)
    """
    model = VAE(input_dim=5, latent_dim=32)
    model.to(device)

    model = torch.compile(model, mode="reduce-overhead")

    data = data.T
    train = data[:int(train_percent * data.shape[0])]
    test = data[int(train_percent * data.shape[0]):]

    train_tensor = torch.as_tensor(train, dtype=torch.float32, device="cuda")
    test_tensor = torch.as_tensor(test, dtype=torch.float32, device="cuda")

    train_vae(model, train_tensor, test_tensor)
    return eval_vae(model, test_tensor)
