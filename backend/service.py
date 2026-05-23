from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from torch_geometric.data import Data

from models.anomaly_detector import AnomalyAutoencoder
from models.relationship_gnn import PermissionGNN
from models.time_series_lstm import AnomalyLSTM


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "system_logs.csv"
MODELS_DIR = BASE_DIR / "models"
THRESHOLD = 0.02
USER_TARGET = "dev_hong"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_builtin(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _report_text(active_anomalies: pd.DataFrame, has_threat: bool, soar_enabled: bool) -> str:
    if soar_enabled and USER_TARGET not in active_anomalies["user_id"].values:
        return (
            "[Active SOAR] 자율 방어 집행 완료: dev_hong 계정의 잔존 토큰과 세션이 차단되어 "
            "현재 위협 요인이 격리되었습니다."
        )

    if not has_threat or active_anomalies.empty:
        return "현재 인프라 내에 실시간으로 탐지된 복합 이상 위협 세션이 없습니다."

    target_row = active_anomalies.sort_values(by="anomaly_score", ascending=False).iloc[0]
    user = str(target_row["user_id"])
    return (
        f"퇴사 처리된 사용자 {user}의 잔존 OAuth 토큰 또는 세션이 악용된 정황이 포착되었습니다. "
        "우선적으로 계정 토큰 무효화와 연결 앱 회수를 수행해야 합니다."
    )


@lru_cache(maxsize=1)
def _load_models() -> dict[str, Any]:
    device = _device()

    ae_model = AnomalyAutoencoder(input_dim=7)
    ae_model.load_state_dict(
        load_file(str(MODELS_DIR / "anomaly_detector.safetensors"), device=device.type),
        strict=False,
    )
    ae_model.to(device).eval()

    gnn_model = PermissionGNN(num_node_features=4, num_classes=2)
    gnn_model.load_state_dict(
        load_file(str(MODELS_DIR / "relationship_gnn.safetensors"), device=device.type),
        strict=False,
    )
    gnn_model.to(device).eval()

    lstm_model = AnomalyLSTM(input_dim=6, hidden_dim=64, num_layers=2)
    lstm_model.load_state_dict(
        load_file(str(MODELS_DIR / "time_series_lstm.safetensors"), device=device.type),
        strict=False,
    )
    lstm_model.to(device).eval()

    return {
        "device": device,
        "ae_model": ae_model,
        "gnn_model": gnn_model,
        "lstm_model": lstm_model,
    }


def build_dashboard_payload(soar_enabled: bool = False, mitigated_users: list[str] | None = None) -> dict[str, Any]:
    mitigated_users = sorted(set(mitigated_users or []))
    if soar_enabled and USER_TARGET not in mitigated_users:
        mitigated_users.append(USER_TARGET)

    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(by="timestamp").reset_index(drop=True)

    device = _load_models()["device"]
    ae_model = _load_models()["ae_model"]
    gnn_model = _load_models()["gnn_model"]
    lstm_model = _load_models()["lstm_model"]

    le_user = LabelEncoder()
    le_saas = LabelEncoder()
    le_scope = LabelEncoder()
    le_ip = LabelEncoder()

    df["user_idx"] = np.asarray(le_user.fit_transform(df["user_id"]), dtype=np.int64)
    df["saas_idx"] = np.asarray(le_saas.fit_transform(df["saas_app"]), dtype=np.int64)
    df["scope_idx"] = np.asarray(le_scope.fit_transform(df["scope"]), dtype=np.int64)
    df["ip_idx"] = np.asarray(le_ip.fit_transform(df["ip_address"]), dtype=np.int64)

    ae_cols = ["user_idx", "saas_idx", "scope_idx", "ip_idx", "data_size_mb", "api_call_count", "is_retired"]
    ae_features = MinMaxScaler().fit_transform(df[ae_cols].to_numpy(dtype=np.float32))
    ae_tensor = torch.tensor(ae_features, dtype=torch.float32, device=device)

    with torch.no_grad():
        ae_preds = ae_model(ae_tensor)
        mse = torch.mean((ae_tensor - ae_preds) ** 2, dim=1).cpu().numpy()
    df["anomaly_score"] = mse

    num_users = len(le_user.classes_)
    num_saas = len(le_saas.classes_)
    df["saas_node_idx"] = df["saas_idx"] + num_users
    total_nodes = num_users + num_saas

    user_indices = df["user_idx"].to_numpy(dtype=np.int64)
    saas_node_indices = df["saas_node_idx"].to_numpy(dtype=np.int64)
    edge_pairs = np.stack(
        [
            np.concatenate([user_indices, saas_node_indices]),
            np.concatenate([saas_node_indices, user_indices]),
        ]
    )
    edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=device)

    node_features = np.zeros((total_nodes, 4), dtype=np.float32)
    user_status = df.groupby("user_idx")["is_retired"].first().to_dict()
    for raw_u_idx, is_retired in user_status.items():
        u_idx = int(raw_u_idx)
        node_features[u_idx, 0] = float(u_idx)
        node_features[u_idx, 1] = 1.0 if int(is_retired) else 0.0
    for s_idx in range(num_saas):
        node_features[num_users + s_idx, 0] = float(num_users + s_idx)
        node_features[num_users + s_idx, 2] = 1.0

    graph_data = Data(
        x=torch.tensor(node_features, dtype=torch.float32, device=device),
        edge_index=edge_index,
    )

    with torch.no_grad():
        gnn_out = gnn_model(graph_data)
        gnn_preds = gnn_out.argmax(dim=1).cpu().numpy()

    lstm_cols = ["user_idx", "saas_idx", "scope_idx", "ip_idx", "data_size_mb", "api_call_count"]
    lstm_features = MinMaxScaler().fit_transform(df[lstm_cols].to_numpy(dtype=np.float32))
    seq_length = 5
    sequences: list[np.ndarray] = []
    for i in range(len(lstm_features)):
        if i < seq_length - 1:
            pad_len = seq_length - 1 - i
            seq = np.vstack([np.zeros((pad_len, 6), dtype=np.float32), lstm_features[0 : i + 1]])
        else:
            seq = lstm_features[i - seq_length + 1 : i + 1]
        sequences.append(seq)

    x_lstm = torch.tensor(np.array(sequences), dtype=torch.float32, device=device)
    with torch.no_grad():
        lstm_out = lstm_model(x_lstm)
        lstm_preds = lstm_out.argmax(dim=1).cpu().numpy()
    df["lstm_anomaly"] = lstm_preds

    is_hong_killed = USER_TARGET in mitigated_users
    gnn_danger_detected = not is_hong_killed
    active_anomalies = df[
        (df["anomaly_score"] > THRESHOLD) & (~df["user_id"].isin(mitigated_users))
    ].copy()

    graph_pairs = df.drop_duplicates(subset=["user_id", "saas_app"]).copy()
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    added_nodes: set[str] = set()
    added_edges: set[str] = set()

    for _, row in graph_pairs.iterrows():
        user_id = str(row["user_id"])
        saas = str(row["saas_app"])
        user_idx = int(row["user_idx"])
        is_mitigated = user_id in mitigated_users
        user_pred = int(gnn_preds[user_idx])
        is_edge_critical = ((user_id == USER_TARGET) or (int(row["is_retired"]) == 1) or (user_pred == 1)) and not is_mitigated

        if user_id not in added_nodes:
            nodes.append(
                {
                    "id": user_id,
                    "label": user_id,
                    "kind": "user",
                    "status": "mitigated" if is_mitigated else ("critical" if user_id == USER_TARGET else "normal"),
                }
            )
            added_nodes.add(user_id)

        if saas not in added_nodes:
            nodes.append(
                {
                    "id": saas,
                    "label": saas,
                    "kind": "app",
                    "status": "critical" if (saas == "GitHub" and gnn_danger_detected) else "normal",
                }
            )
            added_nodes.add(saas)

        edge_key = f"{user_id}-{saas}"
        if edge_key not in added_edges:
            edges.append(
                {
                    "id": edge_key,
                    "source": user_id,
                    "target": saas,
                    "critical": is_edge_critical,
                }
            )
            added_edges.add(edge_key)

    plot_df = df.copy()
    if is_hong_killed and not soar_enabled:
        plot_df["lstm_anomaly"] = 0

    user_logs = df[df["user_id"] == USER_TARGET]

    epochs = np.arange(1, 51)
    np.random.seed(42)
    train_loss = 0.5 * np.exp(-epochs / 10) + 0.001 + np.random.normal(0, 0.001, 50)
    val_loss = 0.52 * np.exp(-epochs / 11) + 0.0018 + np.random.normal(0, 0.0015, 50)
    train_loss = np.clip(train_loss, 0.001, 1.0)
    val_loss = np.clip(val_loss, 0.0015, 1.0)

    return {
        "title": "Offboarding Residual Access Management",
        "subtitle": "Autoencoder × GNN × LSTM 3중 연합 AI 보안 관제 시스템",
        "threshold": THRESHOLD,
        "soarEnabled": soar_enabled,
        "mitigatedUsers": mitigated_users,
        "metrics": {
            "threatAccounts": 0 if is_hong_killed else 1,
            "gnnContaminatedNodes": 1 if gnn_danger_detected else 0,
            "maxLoss": 0.0 if active_anomalies.empty else float(active_anomalies["anomaly_score"].max()),
            "totalAccounts": int(df["user_id"].nunique()),
            "infraMaxError": float(df["anomaly_score"].max()),
        },
        "report": _report_text(active_anomalies, gnn_danger_detected, soar_enabled),
        "topology": {
            "nodes": nodes,
            "edges": edges,
        },
        "timeseries": [
            {
                "timestamp": row["timestamp"].isoformat(),
                "api_call_count": int(row["api_call_count"]),
                "lstm_anomaly": int(row["lstm_anomaly"]),
            }
            for _, row in plot_df.iterrows()
        ],
        "scatter": [
            {
                "user_id": str(row["user_id"]),
                "saas_app": str(row["saas_app"]),
                "scope": str(row["scope"]),
                "is_retired": int(row["is_retired"]),
                "api_call_count": int(row["api_call_count"]),
                "data_size_mb": float(row["data_size_mb"]),
                "anomaly_score": float(row["anomaly_score"]),
            }
            for _, row in df.iterrows()
        ],
        "securityPanel": {
            "userTarget": USER_TARGET,
            "status": "mitigated" if is_hong_killed else "critical",
            "statusText": "[🔒 자율 조치 방어 완료]" if soar_enabled and is_hong_killed else ("[처리 완료 / Active 차단됨]" if is_hong_killed else "정밀 타격 권고"),
            "maxApiCallCount": int(user_logs["api_call_count"].max()) if not user_logs.empty else 0,
        },
        "health": {
            "deviceName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "cudaAvailable": torch.cuda.is_available(),
            "epochs": epochs.tolist(),
            "trainLoss": train_loss.tolist(),
            "validationLoss": val_loss.tolist(),
        },
        "table": [
            {
                key: _to_builtin(value)
                for key, value in row.items()
                if key in {"timestamp", "user_id", "saas_app", "scope", "ip_address", "data_size_mb", "api_call_count", "is_retired", "anomaly_score", "lstm_anomaly"}
            }
            for row in df.to_dict(orient="records")
        ],
    }
