import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os

# 우리가 만든 모델 파일들 임포트
from models.anomaly_detector import AnomalyAutoencoder
# (GNN과 LSTM은 데이터 구조 설계 후 확장 가능하도록 여기선 Autoencoder 중심 구현)

# 1. 데이터 로드 및 전처리
# train.py 파일의 preprocess_data 함수를 아래 내용으로 변경해 주세요.

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    
    # 범주형 데이터들을 숫자로 변환 (새 필드 추가)
    le_user = LabelEncoder()
    le_app = LabelEncoder()
    le_scope = LabelEncoder()
    le_ip = LabelEncoder()
    
    df['user_idx'] = le_user.fit_transform(df['user_id'])
    df['saas_idx'] = le_app.fit_transform(df['saas_app'])
    df['scope_idx'] = le_scope.fit_transform(df['scope'])
    df['ip_idx'] = le_ip.fit_transform(df['ip_address'])
    
    # 훈련에 사용할 특성 확장 (OAuth 정보와 호출 빈도 포함!)
    feature_cols = ['user_idx', 'saas_idx', 'scope_idx', 'ip_idx', 'data_size_mb', 'api_call_count', 'is_retired']
    features = df[feature_cols].values
    
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features)
    
    return torch.FloatTensor(scaled_features), scaler, features.shape[1]
# 2. Autoencoder 학습 로직 (이상 징후 탐지용) [cite: 64, 177]
def train_autoencoder(data, input_dim):
    model = AnomalyAutoencoder(input_dim)
    # GPU(RTX 4070 SUPER) 가속 설정 [cite: 197]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    data = data.to(device)
    
    criterion = nn.MSELoss() # 평균 제곱 오차 활용 [cite: 64]
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    print(f"🚀 AI 모델 학습 시작 (Device: {device})...")
    epochs = 100
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # 순전파: 입력 -> 압축 -> 복원
        output = model(data)
        
        # 손실 계산: $$Loss = \frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{x}_i)^2$$ [cite: 64]
        loss = criterion(output, data)
        
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")
            
    return model

# 3. 메인 실행부
if __name__ == "__main__":
    data_path = 'data/system_logs.csv'
    if not os.path.exists(data_path):
        print("❌ 에러: data/system_logs.csv 파일이 없습니다. make_data.py를 먼저 실행하세요.")
    else:
        # 데이터 전처리
        train_data, scaler, input_dim = preprocess_data(data_path)
        
        # 모델 학습
        trained_model = train_autoencoder(train_data, input_dim)
        
        # 학습된 모델 저장 (가중치 파일) [cite: 229, 231]
        # 'of_'를 빼고 state_dict()로 수정합니다.
        torch.save(trained_model.state_dict(), 'models/anomaly_detector.pth')
        print("✅ AI 모델 학습 완료 및 'models/anomaly_detector.pth' 저장 성공!")
        