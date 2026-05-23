import os
import time
import random
import csv
from datetime import datetime

# 로그 파일 타겟 경로
LOG_FILE = os.path.join('data', 'system_logs.csv')

# CSV 헤더 정의
HEADERS = ['timestamp', 'user_id', 'saas_app', 'scope', 'ip_address', 'data_size_mb', 'api_call_count', 'is_retired']

# 재직자 풀 및 정상 행동 범위
NORMAL_USERS = {
    'admin_kim': {'apps': ['Google_Workspace', 'Slack', 'Notion_AI', 'OpenAI_API'], 'ip': '192.168.10.15'},
    'sec_park': {'apps': ['Google_Workspace', 'Slack'], 'ip': '192.168.10.45'},
    'mkt_choi': {'apps': ['Slack', 'Notion_AI'], 'ip': '211.234.56.78'},
    'intern_lee': {'apps': ['Slack'], 'ip': '192.168.10.99'}
}

def get_scope(app):
    if app in ['GitHub', 'OpenAI_API']:
        return 'read:data'
    elif app == 'Google_Workspace':
        return 'write:files'
    else:
        return 'read:user'

def generate_single_log():
    now = datetime.now()
    
    # 2% 확률로 위협 시퀀스(퇴사자 우회 공격) 기습 인젝션
    if random.random() < 0.02:
        # ✨ [버그 수정]: 타임스탬프는 현재 real-time 흐름을 유지해야 그래프 끝단에 실시간으로 보입니다!
        return [
            now.strftime('%Y-%m-%d %H:%M:%S.%f'),
            'dev_hong',
            'GitHub',
            'full_admin_repo',  # 공격용 과도한 권한 스코프
            '103.24.12.56',     # 사외/해외 IP 대역
            round(random.uniform(700.0, 1200.0), 6), # 700MB 이상의 대규모 탈취
            random.randint(1000, 3000),             # 비정상 API 폭주
            True                # 퇴사자(is_retired = True)
        ]
    else:
        user_id = random.choice(list(NORMAL_USERS.keys()))
        user_info = NORMAL_USERS[user_id]
        app = random.choice(user_info['apps'])
        
        return [
            now.strftime('%Y-%m-%d %H:%M:%S.%f'),
            user_id,
            app,
            get_scope(app),
            user_info['ip'],
            round(random.uniform(0.1, 10.0), 6),  # 수 MB대의 정상 트래픽
            random.randint(1, 49),                # 50회 미만의 평범한 호출
            False               # 현직자(is_retired = False)
        ]

def main():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    file_exists = os.path.isfile(LOG_FILE)
    
    with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(HEADERS)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 📄 새 로그 파일 생성 완결: {LOG_FILE}")
    
    print(f"🚀 실시간 시스템 로그 파이프라인 가동 시작...")
    
    try:
        while True:
            log_entry = generate_single_log()
            
            with open(LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(log_entry)
            
            is_attack = log_entry[-1]
            timestamp_str = log_entry[0][:19]
            if is_attack:
                print(f"[{timestamp_str}] 🚨 [CRITICAL ALERT] {log_entry[1]} ({log_entry[2]}) - {log_entry[5]}MB 대량 인젝션!")
            else:
                print(f"[{timestamp_str}] ➡️ [INGESTED] {log_entry[1]} ({log_entry[2]}) - {log_entry[5]}MB 수집 완료")
                
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n🛑 파이프라인이 중단되었습니다.")

if __name__ == '__main__':
    main()