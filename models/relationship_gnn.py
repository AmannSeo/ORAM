import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv # [cite: 106]

class PermissionGNN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(PermissionGNN, self).__init__()
        # 그래프 컨볼루션 레이어: 노드 간의 관계를 학습 [cite: 106, 148]
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        # 관계 정보 전파
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)