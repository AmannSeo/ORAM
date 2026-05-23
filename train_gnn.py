import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.preprocessing import LabelEncoder
import os

# 이전에 정의한 GNN 모델 임포트
from models.relationship_gnn import PermissionGNN

def build_graph_and_train():
    # 1. 데이터 로드
    if not os.path.exists('data/system_logs.csv'):
        print("❌ 에러: data/system_logs.csv 파일이 없습니다. make_data.py를 먼저 실행하세요.")
        return
    
    df = pd.read_csv('data/system_logs.csv')
    
    # 2. 노드 인덱싱 통합 처리 (User 노드와 SaaS 앱 노드를 하나의 그래프 인덱스로 융합)
    user_le = LabelEncoder()
    saas_le = LabelEncoder()
    
    df['user_idx'] = user_le.fit_transform(df['user_id'])
    df['saas_idx'] = saas_le.fit_transform(df['saas_app'])
    
    num_users = len(user_le.classes_)
    num_saas = len(saas_le.classes_)
    
    # SaaS 노드의 인덱스는 User 노드 개수만큼 뒤로 밀어서 고유 번호 부여
    df['saas_node_idx'] = df['saas_idx'] + num_users
    total_nodes = num_users + num_saas
    
    # 3. GNN 전용 엣지 리스트(Edge Index) 생성
    # User ➔ SaaS 연결 정보 추출
    edge_src = df['user_idx'].values
    edge_dst = df['saas_node_idx'].values
    
    # PyTorch Geometric은 양방향 그래프 형태를 권장하므로 역방향 엣지도 추가
    edge_index = torch.tensor(
        [np.concatenate([edge_src, edge_dst]), np.concatenate([edge_dst, edge_src])], 
        dtype=torch.long
    )
    
    # 4. 노드 특성 행렬(Node Features) 초기화
    # 각 노드의 특징을 4차원 벡터로 구성 (예: [인덱스, 퇴사여부, 0, 0])
    node_features = np.zeros((total_nodes, 4), dtype=np.float32)
    
    # 유저 노드 특성 주입 (퇴사자 여부 매핑)
    user_status = df.groupby('user_idx')['is_retired'].first().to_dict()
    for u_idx, is_retired in user_status.items():
        node_features[u_idx, 0] = float(u_idx)
        node_features[u_idx, 1] = 1.0 if is_retired else 0.0
        
    # SaaS 노드 특성 주입
    for s_idx in range(num_saas):
        node_features[num_users + s_idx, 0] = float(num_users + s_idx)
        node_features[num_users + s_idx, 2] = 1.0  # SaaS 노드 식별 플래그
        
    x = torch.tensor(node_features, dtype=torch.float)
    
    # 5. 노드별 정답 라벨(Target Label) 설정 (0: 정상 자산, 1: 격리/차단 필요 좀비 자산)
    # 퇴사자가 접근한 SaaS 연결점을 인공지능이 분류하도록 라벨링
    labels = np.zeros(total_nodes, dtype=np.int64)
    critical_users = df[df['is_retired'] == True]['user_idx'].unique()
    for cu in critical_users:
        labels[cu] = 1  # 퇴사자 노드는 위험 노드로 지정
        # 퇴사자 계정과 연동되어 오남용된 SaaS 노드도 추적 레이블 부여
        connected_saas = df[df['user_id'] == user_le.inverse_transform([cu])[0]]['saas_node_idx'].unique()
        for cs in connected_saas:
            labels[cs] = 1
            
    y = torch.tensor(labels, dtype=torch.long)
    
    # PyG 전용 데이터 객체 컴파일
    graph_data = Data(x=x, edge_index=edge_index, y=y)
    
    # 6. GNN 신경망 모델 가동 및 RTX 4070 SUPER GPU 캐스팅
    model = PermissionGNN(num_node_features=4, num_classes=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    graph_data = graph_data.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    print(f"🚀 GNN 그래프 신경망 관계 구조 학습 개시 (Device: {device})...")
    
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(graph_data)
        loss = F.nll_loss(out, graph_data.y)  # 음의 로그 우도 손실 함수 연산
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 40 == 0:
            print(f"Graph Epoch [{epoch+1}/200] | 관계망 구조 학습 손실률(Loss): {loss.item():.6f}")
            
    # 학습 완료된 GNN 모델 가중치 박제
    torch.save(model.state_dict(), 'models/relationship_gnn.pth')
    print("✅ GNN 신경망 엔진 가동 완료 및 'models/relationship_gnn.pth' 저장 성공!")

if __name__ == "__main__":
    build_graph_and_train()