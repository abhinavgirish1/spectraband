import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, n_classes, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, ceil_mode=True),  # ceil_mode so k=5 doesn't pool down to 0

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, ceil_mode=True),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, ceil_mode=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


if __name__ == "__main__":
    import torch

    model = CNN1D(n_classes=14)
    print(sum(p.numel() for p in model.parameters()), "params")

    x = torch.randn(8, 1, 200)
    print(model(x).shape)
