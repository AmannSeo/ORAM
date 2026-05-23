import { useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph2D from 'react-force-graph-2d'
import Plot from 'react-plotly.js'

const TOKEN_STORAGE_KEY = 'oram-access-token'

const menus = [
  '실시간 AI 위협 지도 (GNN)',
  '시계열 흐름 분석 (LSTM)',
  '위험 세션 정밀 타격',
  'AI 엔진 무결성 진단',
]

const statusPalette = {
  critical: '#ff5a4f',
  normal: '#33c38f',
  mitigated: '#8a94a6',
}

const themeModes = ['auto', 'light', 'dark']

const themePalette = {
  light: {
    graphBackground: '#f5efe5',
    graphLink: 'rgba(116, 122, 138, 0.28)',
    graphLabel: '#172033',
    chartPaper: '#fdf9f2',
    chartPlot: '#f5efe5',
    chartFont: '#172033',
    trendLine: '#3b6ff2',
  },
  dark: {
    graphBackground: '#08111f',
    graphLink: 'rgba(190, 205, 220, 0.25)',
    graphLabel: '#e7edf7',
    chartPaper: '#08111f',
    chartPlot: '#08111f',
    chartFont: '#dce5f2',
    trendLine: '#8bb8ff',
  },
}

function resolveThemeByTime(date = new Date()) {
  const hour = date.getHours()
  return hour >= 19 || hour < 7 ? 'dark' : 'light'
}

function StatCard({ label, value, hint }) {
  return (
    <article className="stat-card">
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      {hint ? <span className="stat-hint">{hint}</span> : null}
    </article>
  )
}

function App() {
  const [menu, setMenu] = useState(menus[0])
  const [soarEnabled, setSoarEnabled] = useState(false)
  const [mitigatedUsers, setMitigatedUsers] = useState([])
  const [themeMode, setThemeMode] = useState(() => localStorage.getItem('oram-theme-mode') || 'auto')
  const [timeTheme, setTimeTheme] = useState(() => resolveThemeByTime())
  const [accessToken, setAccessToken] = useState(() => localStorage.getItem(TOKEN_STORAGE_KEY) || '')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [authError, setAuthError] = useState('')
  const [loginLoading, setLoginLoading] = useState(false)
  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const settingsRef = useRef(null)

  const resolvedTheme = themeMode === 'auto' ? timeTheme : themeMode
  const theme = themePalette[resolvedTheme]

  useEffect(() => {
    if (!themeModes.includes(themeMode)) {
      setThemeMode('auto')
      return
    }

    localStorage.setItem('oram-theme-mode', themeMode)
  }, [themeMode])

  useEffect(() => {
    const syncTimeTheme = () => setTimeTheme(resolveThemeByTime())

    syncTimeTheme()
    const intervalId = window.setInterval(syncTimeTheme, 60000)
    return () => window.clearInterval(intervalId)
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = resolvedTheme
  }, [resolvedTheme])

  useEffect(() => {
    if (!settingsOpen) {
      return undefined
    }

    const handleOutsideClick = (event) => {
      if (settingsRef.current && !settingsRef.current.contains(event.target)) {
        setSettingsOpen(false)
      }
    }

    const handleEscape = (event) => {
      if (event.key === 'Escape') {
        setSettingsOpen(false)
      }
    }

    window.addEventListener('pointerdown', handleOutsideClick)
    window.addEventListener('keydown', handleEscape)

    return () => {
      window.removeEventListener('pointerdown', handleOutsideClick)
      window.removeEventListener('keydown', handleEscape)
    }
  }, [settingsOpen])

  useEffect(() => {
    let active = true
    const controller = new AbortController()

    if (!accessToken) {
      setLoading(false)
      setPayload(null)
      setError('')
      return () => {
        active = false
        controller.abort()
      }
    }

    const params = new URLSearchParams()
    if (soarEnabled) {
      params.set('soar_enabled', 'true')
    }
    mitigatedUsers.forEach((user) => params.append('mitigated_users', user))

    setLoading(true)
    setError('')

    fetch(`/api/dashboard?${params.toString()}`, {
      signal: controller.signal,
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    })
      .then((response) => {
        if (response.status === 401) {
          localStorage.removeItem(TOKEN_STORAGE_KEY)
          setAccessToken('')
          throw new Error('로그인이 만료되었습니다. 다시 로그인해주세요.')
        }
        if (!response.ok) {
          throw new Error('백엔드 응답을 불러오지 못했습니다.')
        }
        return response.json()
      })
      .then((data) => {
        if (!active) {
          return
        }
        setPayload(data)
      })
      .catch((fetchError) => {
        if (!active || fetchError.name === 'AbortError') {
          return
        }
        setError(fetchError.message)
      })
      .finally(() => {
        if (active) {
          setLoading(false)
        }
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [accessToken, mitigatedUsers, soarEnabled])

  const handleLoginSubmit = (event) => {
    event.preventDefault()
    setAuthError('')
    setLoginLoading(true)

    fetch('/api/auth/login', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ username, password }),
    })
      .then(async (response) => {
        const data = await response.json()
        if (!response.ok) {
          throw new Error(data.detail || '로그인에 실패했습니다.')
        }

        localStorage.setItem(TOKEN_STORAGE_KEY, data.accessToken)
        setAccessToken(data.accessToken)
      })
      .catch((loginError) => {
        setAuthError(loginError.message)
      })
      .finally(() => {
        setLoginLoading(false)
      })
  }

  const handleLogout = () => {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
    setAccessToken('')
    setPayload(null)
    setMitigatedUsers([])
    setSoarEnabled(false)
    setSettingsOpen(false)
  }

  const graphData = useMemo(() => {
    if (!payload) {
      return { nodes: [], links: [] }
    }
    return {
      nodes: payload.topology.nodes,
      links: payload.topology.edges.map((edge) => ({ ...edge })),
    }
  }, [payload])

  const killSwitch = () => {
    setMitigatedUsers((current) => (current.includes('dev_hong') ? current : [...current, 'dev_hong']))
  }

  const resetMitigation = () => {
    setMitigatedUsers([])
    setSoarEnabled(false)
  }

  if (!accessToken) {
    return (
      <div className="shell login-shell">
        <main className="login-main">
          <form className="auth-card" onSubmit={handleLoginSubmit}>
            <span className="section-label">Admin Sign In</span>
            <h2>ORAM 로그인</h2>
            <p>기본 계정으로 로그인해 대시보드에 접근하세요.</p>

            <label className="field-label" htmlFor="username">아이디</label>
            <input
              id="username"
              className="auth-input"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              placeholder="아이디를 입력하세요"
            />

            <label className="field-label" htmlFor="password">비밀번호</label>
            <input
              id="password"
              type="password"
              className="auth-input"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              placeholder="비밀번호를 입력하세요"
            />

            {authError ? <p className="error-text">{authError}</p> : null}

            <button className="danger-button" type="submit" disabled={loginLoading}>
              {loginLoading ? '로그인 중...' : '로그인'}
            </button>
          </form>
        </main>
      </div>
    )
  }

  if (loading && !payload) {
    return <div className="shell loading-screen">데이터를 불러오는 중입니다...</div>
  }

  if (error && !payload) {
    return <div className="shell loading-screen error-screen">{error}</div>
  }

  if (!payload) {
    return <div className="shell loading-screen">대시보드 데이터를 준비하는 중입니다...</div>
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand-block">
          <span className="brand-kicker">ORAM Console</span>
          <h1>{payload.title}</h1>
          <p>{payload.subtitle}</p>
        </div>

        <div className="menu-block">
          <span className="section-label">보안 관제 레이어</span>
          {menus.map((item) => (
            <button
              key={item}
              className={item === menu ? 'menu-button active' : 'menu-button'}
              onClick={() => setMenu(item)}
            >
              {item}
            </button>
          ))}
        </div>
      </aside>

      <main className="content">
        <header className="top-nav">
          <div className="top-nav-meta">
            <span className="section-label">System Status</span>
            <p>
              API 임계값 {payload.threshold} · 격리 사용자 {payload.mitigatedUsers.join(', ') || '없음'}
            </p>
          </div>

          <label className="top-nav-toggle">
            <span>무인 자율 방어 모드</span>
            <input
              type="checkbox"
              checked={soarEnabled}
              onChange={(event) => setSoarEnabled(event.target.checked)}
            />
          </label>

          <div className="top-nav-actions" ref={settingsRef}>
            <button
              className="icon-button"
              type="button"
              onClick={() => setSettingsOpen((current) => !current)}
              aria-label="설정 열기"
              aria-expanded={settingsOpen}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 8.3a3.7 3.7 0 1 0 0 7.4 3.7 3.7 0 0 0 0-7.4Zm9 4.2-.98-.57a7.8 7.8 0 0 0-.23-.55l.28-1.11a1 1 0 0 0-.28-.97l-1.02-1.02a1 1 0 0 0-.97-.28l-1.11.28a7.8 7.8 0 0 0-.55-.23l-.57-.98a1 1 0 0 0-.87-.5h-1.44a1 1 0 0 0-.87.5l-.57.98c-.19.07-.37.15-.55.23l-1.11-.28a1 1 0 0 0-.97.28L4.2 9.3a1 1 0 0 0-.28.97l.28 1.11c-.08.18-.16.36-.23.55l-.98.57a1 1 0 0 0-.5.87v1.44c0 .36.19.69.5.87l.98.57c.07.19.15.37.23.55l-.28 1.11a1 1 0 0 0 .28.97l1.02 1.02c.26.26.64.36.97.28l1.11-.28c.18.08.36.16.55.23l.57.98c.18.31.51.5.87.5h1.44c.36 0 .69-.19.87-.5l.57-.98c.19-.07.37-.15.55-.23l1.11.28c.33.08.71-.02.97-.28l1.02-1.02a1 1 0 0 0 .28-.97l-.28-1.11c.08-.18.16-.36.23-.55l.98-.57c.31-.18.5-.51.5-.87v-1.44a1 1 0 0 0-.5-.87Z" />
              </svg>
            </button>

            {settingsOpen ? (
              <div className="settings-popover" role="dialog" aria-label="설정 패널">
                <div className="settings-group">
                  <span className="section-label">테마 모드</span>
                  <div className="theme-switcher" role="tablist" aria-label="테마 선택">
                    {themeModes.map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        className={mode === themeMode ? 'theme-button active' : 'theme-button'}
                        onClick={() => setThemeMode(mode)}
                      >
                        {mode === 'auto' ? '자동' : mode === 'light' ? '라이트' : '다크'}
                      </button>
                    ))}
                  </div>
                  <p className="theme-caption">
                    현재 적용: {resolvedTheme === 'dark' ? '다크' : '라이트'}
                    {themeMode === 'auto' ? ' · 사용자 시간 기준 자동 전환' : ' · 수동 고정'}
                  </p>
                </div>

                {error ? <p className="error-text">{error}</p> : null}
              </div>
            ) : null}

            <button className="ghost-button top-logout-button" type="button" onClick={handleLogout}>
              로그아웃
            </button>
          </div>
        </header>

        <div className="content-body">
          <section className="hero">
            <div>
              <span className="section-label">Operational Overview</span>
              <h2>퇴사자 잔존 권한 리스크를 프런트와 백엔드로 분리한 운영 화면</h2>
              <p>{payload.report}</p>
            </div>
            <div className="hero-badge">Python API + React Client</div>
          </section>

          <section className="stats-grid">
            <StatCard label="관제 대상 위협 계정" value={`${payload.metrics.threatAccounts}개`} />
            <StatCard label="GNN 구조적 오염 노드" value={`${payload.metrics.gnnContaminatedNodes}개`} />
            <StatCard label="최고 위험 지수" value={payload.metrics.maxLoss.toFixed(4)} />
            <StatCard label="총 모니터링 계정" value={`${payload.metrics.totalAccounts}개`} hint={`전역 최대 오차 ${payload.metrics.infraMaxError.toFixed(4)}`} />
          </section>

          {menu === menus[0] ? (
            <section className="panel panel-large">
              <div className="panel-header">
                <div>
                  <span className="section-label">GNN Topology</span>
                  <h3>실시간 AI 위협 지도</h3>
                </div>
              </div>
              <div className="graph-wrap">
                <ForceGraph2D
                  graphData={graphData}
                  backgroundColor={theme.graphBackground}
                  linkColor={(link) => (link.critical ? '#ff5a4f' : theme.graphLink)}
                  nodeLabel={(node) => `${node.label} (${node.status})`}
                  nodeCanvasObject={(node, ctx, globalScale) => {
                    const label = node.label
                    const fontSize = 14 / globalScale
                    ctx.font = `${fontSize}px IBM Plex Sans KR`
                    ctx.fillStyle = statusPalette[node.status] || '#9cb4d8'
                    ctx.beginPath()
                    ctx.arc(node.x, node.y, node.kind === 'app' ? 10 : 8, 0, 2 * Math.PI)
                    ctx.fill()
                    ctx.fillStyle = theme.graphLabel
                    ctx.fillText(label, node.x + 12, node.y + 4)
                  }}
                />
              </div>
            </section>
          ) : null}

          {menu === menus[1] ? (
            <section className="panel panel-large">
              <div className="panel-header">
                <div>
                  <span className="section-label">LSTM Timeline</span>
                  <h3>시계열 흐름 분석</h3>
                </div>
              </div>
              <div className="plot-wrap plot-wrap-lg">
                <Plot
                  data={[
                    {
                      x: payload.timeseries.map((row) => row.timestamp),
                      y: payload.timeseries.map((row) => row.api_call_count),
                      mode: 'lines+markers',
                      marker: {
                        color: payload.timeseries.map((row) => (row.lstm_anomaly ? '#ff5a4f' : '#33c38f')),
                        size: 7,
                      },
                      line: { color: theme.trendLine, width: 2 },
                      name: 'API Call Count',
                    },
                  ]}
                  layout={{
                    autosize: true,
                    paper_bgcolor: theme.chartPaper,
                    plot_bgcolor: theme.chartPlot,
                    font: { color: theme.chartFont },
                    margin: { l: 40, r: 20, t: 30, b: 40 },
                  }}
                  config={{ displayModeBar: false, responsive: true }}
                  style={{ width: '100%', height: '100%' }}
                  useResizeHandler
                />
              </div>
            </section>
          ) : null}

          {menu === menus[2] ? (
            <section className="split-grid">
              <article className="panel panel-large">
                <div className="panel-header">
                  <div>
                    <span className="section-label">Risk Scatter</span>
                    <h3>위험 세션 정밀 타격</h3>
                  </div>
                </div>
                <div className="plot-wrap plot-wrap-lg">
                  <Plot
                    data={[
                      {
                        x: payload.scatter.map((row) => row.api_call_count),
                        y: payload.scatter.map((row) => row.data_size_mb),
                        text: payload.scatter.map((row) => `${row.user_id} / ${row.saas_app}`),
                        mode: 'markers',
                        type: 'scatter',
                        marker: {
                          size: 14,
                          color: payload.scatter.map((row) => row.anomaly_score),
                          colorscale: 'Reds',
                          showscale: true,
                        },
                      },
                    ]}
                    layout={{
                      autosize: true,
                      paper_bgcolor: theme.chartPaper,
                      plot_bgcolor: theme.chartPlot,
                      font: { color: theme.chartFont },
                      margin: { l: 40, r: 20, t: 30, b: 40 },
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%', height: '100%' }}
                    useResizeHandler
                  />
                </div>
              </article>

              <article className="panel action-panel">
                <span className="section-label">Active Defense</span>
                <h3>{payload.securityPanel.userTarget}</h3>
                <p>{payload.securityPanel.statusText}</p>
                <p>최대 API 호출 수: 분당 {payload.securityPanel.maxApiCallCount}회</p>
                <div className="action-row">
                  <button className="danger-button" onClick={killSwitch} disabled={payload.securityPanel.status === 'mitigated'}>
                    Kill Switch 집행
                  </button>
                  <button className="ghost-button" onClick={resetMitigation}>
                    상태 초기화
                  </button>
                </div>
              </article>
            </section>
          ) : null}

          {menu === menus[3] ? (
            <section className="panel panel-large">
              <div className="panel-header">
                <div>
                  <span className="section-label">Health Check</span>
                  <h3>AI 엔진 무결성 진단</h3>
                </div>
                <div className="hero-badge small">{payload.health.deviceName}</div>
              </div>
              <div className="plot-wrap plot-wrap-md">
                <Plot
                  data={[
                    {
                      x: payload.health.epochs,
                      y: payload.health.trainLoss,
                      mode: 'lines',
                      name: 'Train Loss',
                      line: { color: '#33c38f', width: 3 },
                    },
                    {
                      x: payload.health.epochs,
                      y: payload.health.validationLoss,
                      mode: 'lines',
                      name: 'Validation Loss',
                      line: { color: '#ff8f6b', width: 3, dash: 'dash' },
                    },
                  ]}
                  layout={{
                    autosize: true,
                    paper_bgcolor: theme.chartPaper,
                    plot_bgcolor: theme.chartPlot,
                    font: { color: theme.chartFont },
                    margin: { l: 40, r: 20, t: 30, b: 40 },
                  }}
                  config={{ displayModeBar: false, responsive: true }}
                  style={{ width: '100%', height: '100%' }}
                  useResizeHandler
                />
              </div>
            </section>
          ) : null}
        </div>
      </main>
    </div>
  )
}

export default App
