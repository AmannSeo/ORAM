import torch
import torch.nn as nn

class AnomalyAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(AnomalyAutoencoder, self).__init__()
        # 인코더: 데이터를 핵심 특징으로 압축 [cite: 10, 82]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        # 디코더: 압축된 특징을 다시 원래 데이터로 복원 [cite: 12]
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# 오차 계산 수식 (MSE):
# $$Loss = \frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{x}_i)^2$$ [cite: 12]