import torch
from safetensors.torch import save_file
from models.anomaly_detector import AnomalyAutoencoder
from models.relationship_gnn import PermissionGNN
from models.time_series_lstm import AnomalyLSTM
import os

# 안전하게 CPU 상태에서 가중치 이동 작업 진행
device = torch.device('cpu')
os.makedirs('models', exist_ok=True)

print("⚡ 3중 AI 엔진 가중치 변환 파이프라인 가동...")

# 1. 1호기 Autoencoder 변환
if os.path.exists('models/anomaly_detector.pth'):
    ae_model = AnomalyAutoencoder(input_dim=7) # 기존 7개 컬럼 기준
    ae_model.load_state_dict(torch.load('models/anomaly_detector.pth', map_location=device))
    save_file(ae_model.state_dict(), 'models/anomaly_detector.safetensors')
    print("✅ 1호기: anomaly_detector.safetensors 생성 완료")

# 2. 2호기 GNN 변환
if os.path.exists('models/relationship_gnn.pth'):
    gnn_model = PermissionGNN(num_node_features=4, num_classes=2)
    gnn_model.load_state_dict(torch.load('models/relationship_gnn.pth', map_location=device))
    save_file(gnn_model.state_dict(), 'models/relationship_gnn.safetensors')
    print("✅ 2호기: relationship_gnn.safetensors 생성 완료")

# 3. 3호기 LSTM 변환
if os.path.exists('models/time_series_lstm.pth'):
    lstm_model = AnomalyLSTM(input_dim=6, hidden_dim=64, num_layers=2)
    lstm_model.load_state_dict(torch.load('models/time_series_lstm.pth', map_location=device))
    save_file(lstm_model.state_dict(), 'models/time_series_lstm.safetensors')
    print("✅ 3호기: time_series_lstm.safetensors 생성 완료")

print("🎉 모든 가중치가 무결성 safetensors 규격으로 성공적으로 리팩토링되었습니다!")