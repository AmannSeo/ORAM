import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 1. 시뮬레이션 설정 데이터
num_records = 2000
timestamps = [datetime.now() - timedelta(minutes=i*5) for i in range(num_records)]

# ✨ [핵심 교정]: 실제 기업처럼 부서별/역할별 앱과 IP를 철저히 격리합니다.
user_roles = {
    'admin_kim': {'apps': ['Google_Workspace', 'GitHub', 'Slack', 'Notion_AI', 'OpenAI_API'], 'ip': '192.168.10.15'},
    'dev_hong': {'apps': ['GitHub', 'OpenAI_API'], 'ip': '192.168.10.22'},
    'sec_park': {'apps': ['Google_Workspace', 'Slack'], 'ip': '192.168.10.45'},
    'mkt_choi': {'apps': ['Slack', 'Notion_AI'], 'ip': '211.234.56.78'},
    'intern_lee': {'apps': ['Slack'], 'ip': '192.168.10.99'}
}

users_pool = list(user_roles.keys())
np.random.seed(42)

user_list = np.random.choice(users_pool, num_records)
saas_list = []
ip_list = []
scope_list = []
data_sizes = np.random.uniform(0.1, 10.0, num_records)
api_calls = np.random.randint(1, 15, num_records)
is_retired_list = [False] * num_records

# 역할 기반 매핑 루프
for u in user_list:
    role = user_roles[u]
    chosen_app = np.random.choice(role['apps'])
    saas_list.append(chosen_app)
    ip_list.append(role['ip'])
    
    if chosen_app in ['GitHub', 'OpenAI_API']:
        scope_list.append('read:data')
    elif chosen_app == 'Google_Workspace':
        scope_list.append('write:files')
    else:
        scope_list.append('read:user')

data = {
    'timestamp': timestamps,
    'user_id': user_list,
    'saas_app': saas_list,
    'scope': scope_list,
    'ip_address': ip_list,
    'data_size_mb': data_sizes,
    'api_call_count': api_calls,
    'is_retired': is_retired_list
}
df = pd.DataFrame(data)

# 🚨 [위협 시나리오] dev_hong 퇴사 후 유령 토큰으로 GitHub에만 정밀 타격 우회 침입
anomaly_records = 10
anomaly_data = {
    'timestamp': [datetime.now() - timedelta(minutes=j) for j in range(anomaly_records)],
    'user_id': ['dev_hong'] * anomaly_records,
    'saas_app': ['GitHub'] * anomaly_records,
    'scope': ['full_admin_repo'] * anomaly_records,
    'ip_address': ['103.24.12.56'] * anomaly_records, # 싱가포르 공격 IP
    'data_size_mb': [850.0] * anomaly_records,
    'api_call_count': [2400] * anomaly_records,      # 분당 2400번 폭발적 호출
    'is_retired': [True] * anomaly_records
}

df_anomaly = pd.DataFrame(anomaly_data)
df = pd.concat([df, df_anomaly], ignore_index=True)

# CSV 저장
df.to_csv('data/system_logs.csv', index=False)
print("✅ 버그 교정용 역할 기반(RBAC) 데이터셋 생성 완료!")