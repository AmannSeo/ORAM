import torch
import torch.nn as nn

class AccessPatternLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(AccessPatternLSTM, self).__init__()
        # LSTM: 데이터의 시간적 순서와 흐름을 기억 [cite: 60, 84]
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1) # 위험 점수(0~1) 산출

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return torch.sigmoid(out)