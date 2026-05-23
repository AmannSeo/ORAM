import torch
import torch.nn as nn

class AnomalyLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2):
        super(AnomalyLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM 레이어 구성 (batch_first=True 설정으로 데이터 형식을 [배치, 시퀀스 길이, 특성 수]로 맞춤)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        
        # 최종 분류를 위한 전결합층 (정상: 0 / 이상 패턴: 1)
        self.fc = nn.Linear(hidden_dim, 2)
        
    def forward(self, x):
        # 초기 은닉 상태(h0)와 셀 상태(c0)를 GPU/CPU 장치에 맞게 초기화
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # LSTM 순방향 연산
        out, _ = self.lstm(x, (h0, c0))
        
        # 시퀀스의 가장 마지막 시점(Last Time Step)의 출력값만 취해서 분류기로 전달
        out = self.fc(out[:, -1, :])
        return out