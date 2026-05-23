import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from models.time_series_lstm import AnomalyLSTM
import os

def create_sequences(data, labels, seq_length):
    """데이터를 지정된 길이의 시계열 시퀀스로 변환하는 함수"""
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        # 시퀀스 묶음 중 하나라도 이상 징후가 포함되어 있다면 해당 시퀀스 전체를 위험(1)으로 라벨링
        y = 1 if np.any(labels[i:(i + seq_length)] == 1) else 0
        xs.append(x)
        ys.append(y)
    return torch.FloatTensor(np.array(xs)), torch.LongTensor(np.array(ys))

def train_lstm_engine():
    if not os.path.exists('data/system_logs.csv'):
        print("❌ 에러: data/system_logs.csv 파일이 없습니다. make_data.py를 먼저 가동하세요.")
        return
        
    # 1. 데이터 로드 및 시간순 정렬
    df = pd.read_csv('data/system_logs.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    
    # 2. 범주형 데이터 인코딩 및 스케일링
    le_user = LabelEncoder()
    le_saas = LabelEncoder()
    le_scope = LabelEncoder()
    le_ip = LabelEncoder()
    
    df['user_idx'] = le_user.fit_transform(df['user_id'])
    df['saas_idx'] = le_saas.fit_transform(df['saas_app'])
    df['scope_idx'] = le_scope.fit_transform(df['scope'])
    df['ip_idx'] = le_ip.fit_transform(df['ip_address'])
    
    feature_cols = ['user_idx', 'saas_idx', 'scope_idx', 'ip_idx', 'data_size_mb', 'api_call_count']
    features = MinMaxScaler().fit_transform(df[feature_cols].values)
    
    # 정답 레이블 정의 (is_retired가 True이거나 api_call_count가 폭발한 지점을 타겟으로 지정)
    labels = np.where((df['is_retired'] == True) | (df['api_call_count'] > 1000), 1, 0)
    
    # 3. 5단계 룩백(Lookback) 시퀀스 데이터셋 생성
    seq_length = 5
    X_seq, y_seq = create_sequences(features, labels, seq_length)
    
    # 4. 모델 가동 및 GPU 캐스팅
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AnomalyLSTM(input_dim=len(feature_cols), hidden_dim=64, num_layers=2).to(device)
    
    X_seq, y_seq = X_seq.to(device), y_seq.to(device)
    
    # ✨✨ [버그 교정 핵심 매커니즘 주입] ✨✨
    # 극심한 데이터 불균형(정상 2000건 vs 위협 10건)을 깨부수기 위해 이상 데이터(1) 감지 실패 시 150배의 고통 점수 가중치 부여
    class_weights = torch.FloatTensor([1.0, 150.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    print(f"🚀 [불균형 방어벽 완비] LSTM 시계열 딥러닝 신경망 재학습 개시 (Device: {device})...")
    
    # 5. 모델 학습 루프
    model.train()
    for epoch in range(150): # 정밀 학습을 위해 에포크 상향 조율
        optimizer.zero_grad()
        output = model(X_seq)
        loss = criterion(output, y_seq)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 30 == 0:
            print(f"LSTM Epoch [{epoch+1}/150] | 패널티 가중치 반영 손실률(Loss): {loss.item():.6f}")
            
    # 6. 가중치 저장
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/time_series_lstm.pth')
    print("✅ LSTM 시계열 대뇌 피질 가중치 파일 갱신 및 'models/time_series_lstm.pth' 박제 성공!")

if __name__ == "__main__":
    train_lstm_engine()