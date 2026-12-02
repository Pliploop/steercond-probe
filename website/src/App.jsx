import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AUDIO,
  MODELS,
  NA_MODES,
  NOT_MENTIONED,
  PALETTE,
  SHORT,
  buildKdePair,
  cell,
  cellInk,
  deq,
  getDist,
  getFile,
  getJev,
  getJson,
  kdeAt,
  kindOf,
  mix,
  pctOf,
  readUrlState,
  search,
  trimLoop,
  writeUrlState,
  zOf,
} from './lib.js'

const START_INSTR = 'instrumentation'
// The audio Space only allows cross-origin reads from the project site; elsewhere play without the live waveform.
const LIVE_WAVE = typeof window !== 'undefined' && window.location.origin === 'https://pliploop.github.io'

/* ---------- audio: one shared element, full 30 s Music4All clips streamed from Hugging Face ---------- */
function useAudio() {
  const ref = useRef(null)
  const [s, setS] = useState({ idx: null, playing: false, loading: false, t: 0, dur: 30, error: false })

  function el() {
    if (ref.current) return ref.current
    const audio = new Audio()
    audio.preload = 'none'
    if (LIVE_WAVE) audio.crossOrigin = 'anonymous'
    audio.addEventListener('timeupdate', () => setS(p => ({ ...p, t: audio.currentTime })))
    audio.addEventListener('durationchange', () => setS(p => ({ ...p, dur: audio.duration || 30 })))
    audio.addEventListener('playing', () => setS(p => ({ ...p, playing: true, loading: false })))
    audio.addEventListener('pause', () => setS(p => ({ ...p, playing: false })))
    audio.addEventListener('ended', () => setS(p => ({ ...p, playing: false, t: 0 })))
    audio.addEventListener('error', () => setS(p => ({ ...p, playing: false, loading: false, error: true })))
    ref.current = { audio, ctx: null, analyser: null }
    return ref.current
  }

  function wire(r) {
    if (!LIVE_WAVE || r.ctx) return
    try {
      r.ctx = new AudioContext()
      const src = r.ctx.createMediaElementSource(r.audio)
      r.analyser = r.ctx.createAnalyser()
      r.analyser.fftSize = 2048
      src.connect(r.analyser).connect(r.ctx.destination)
    } catch {
      r.analyser = null
    }
  }

  function toggle(idx, id) {
    const r = el()
    wire(r)
    r.ctx?.resume()
    if (s.idx === idx) {
      r.audio.paused ? r.audio.play() : r.audio.pause()
      return
    }
    r.audio.src = AUDIO(id)
    setS({ idx, playing: false, loading: true, t: 0, dur: 30, error: false })
    r.audio.play().catch(() => setS(p => ({ ...p, loading: false, error: true })))
  }

  function toggleCurrent() {
    if (s.idx === null || !ref.current) return
    const { audio } = ref.current
    audio.paused ? audio.play().catch(() => {}) : audio.pause()
  }

  function stop() {
    const r = el()
    r.audio.pause()
    r.audio.removeAttribute('src')
    setS({ idx: null, playing: false, loading: false, t: 0, dur: 30, error: false })
  }

  function seek(f) {
    const r = el()
    if (r.audio.duration) r.audio.currentTime = Math.max(0, Math.min(1, f)) * r.audio.duration
  }

  return { ...s, toggle, toggleCurrent, stop, seek, analyser: () => ref.current?.analyser }
}

function Wave({ audio, theme }) {
  const cv = useRef(null)
  const playing = useRef(audio.playing)
  const themeRef = useRef(theme)
  playing.current = audio.playing
  themeRef.current = theme

  useEffect(() => {
    const a = audio.analyser()
    if (!a || !cv.current) return
    const ctx = cv.current.getContext('2d')
    const buf = new Float32Array(a.fftSize)
    const P = 72
    const pts = new Float32Array(P)
    const span = a.fftSize / 2
    let raf
    const draw = () => {
      raf = requestAnimationFrame(draw)
      a.getFloatTimeDomainData(buf)
      let t0 = 0
      for (let k = 1; k < a.fftSize - span; k++) {
        if (buf[k - 1] < 0 && buf[k] >= 0) {
          t0 = k
          break
        }
      }
      const seg = span / P
      for (let p = 0; p < P; p++) {
        let m = 0
        if (playing.current) {
          for (let k = 0; k < seg; k++) m += buf[t0 + Math.floor(p * seg) + k]
          m /= seg
        }
        pts[p] += (Math.max(-1, Math.min(1, m * 2.2)) - pts[p]) * 0.22
      }
      const { width: w, height: h } = cv.current
      const mid = h / 2
      const x = p => (p / (P - 1)) * w
      const y = p => mid - pts[p] * (mid - 4)
      ctx.clearRect(0, 0, w, h)
      ctx.beginPath()
      ctx.moveTo(0, y(0))
      for (let p = 1; p < P; p++) {
        ctx.quadraticCurveTo(x(p - 1), y(p - 1), (x(p - 1) + x(p)) / 2, (y(p - 1) + y(p)) / 2)
      }
      ctx.lineTo(w, y(P - 1))
      const rgb = themeRef.current === 'dark' ? '224,62,54' : '214,40,40'
      const g = ctx.createLinearGradient(0, 0, w, 0)
      g.addColorStop(0, `rgba(${rgb},.2)`)
      g.addColorStop(0.5, `rgba(${rgb},1)`)
      g.addColorStop(1, `rgba(${rgb},.2)`)
      ctx.strokeStyle = g
      ctx.lineWidth = 2.5
      ctx.lineJoin = ctx.lineCap = 'round'
      ctx.stroke()
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [audio.idx])

  return <canvas ref={cv} width={320} height={64} className="wave" aria-hidden="true" />
}

/* ---------- icons ---------- */
const PlayIcon = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true">
    <path d="M5 3.1v9.8a.5.5 0 0 0 .78.42l7.6-4.9a.5.5 0 0 0 0-.84l-7.6-4.9A.5.5 0 0 0 5 3.1Z" fill="currentColor" />
  </svg>
)
const PauseIcon = () => (
  <svg viewBox="0 0 16 16" aria-hidden="true">
    <rect x="4" y="3" width="2.6" height="10" rx="0.6" fill="currentColor" />
    <rect x="9.4" y="3" width="2.6" height="10" rx="0.6" fill="currentColor" />
  </svg>
)
const ChevronIcon = ({ className = 'ico' }) => (
  <svg className={className} viewBox="0 0 16 16" aria-hidden="true">
    <path d="m4.25 6.25 3.75 3.75 3.75-3.75" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="square" />
  </svg>
)
const ArrowLeftIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M9.75 3.75 5.5 8l4.25 4.25" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="square" />
  </svg>
)
const ArrowRightIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M6.25 3.75 10.5 8l-4.25 4.25" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="square" />
  </svg>
)
const SearchIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <circle cx="7" cy="7" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.4" />
    <path d="m10.5 10.5 3 3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="square" />
  </svg>
)
const SunIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <circle cx="8" cy="8" r="2.8" fill="none" stroke="currentColor" strokeWidth="1.4" />
    <path d="M8 1.8v1.6M8 12.6v1.6M1.8 8h1.6M12.6 8h1.6M3.6 3.6l1.1 1.1M11.3 11.3l1.1 1.1M12.4 3.6l-1.1 1.1M4.7 11.3l-1.1 1.1" stroke="currentColor" strokeWidth="1.3" strokeLinecap="square" />
  </svg>
)
const MoonIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M13 9.7A5.3 5.3 0 0 1 6.3 3a5.4 5.4 0 1 0 6.7 6.7Z" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
  </svg>
)
const LinkIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M6.6 9.4 9.4 6.6M5.2 7.3 3.9 8.6a2.4 2.4 0 0 0 3.4 3.4l1.3-1.3M10.8 8.7l1.3-1.3a2.4 2.4 0 0 0-3.4-3.4L7.4 5.3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
)
const ShuffleIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="M2.5 5h2.2l5.6 6h3.2M11.7 9.2 13.5 11l-1.8 1.8M2.5 11h2.2l1.8-1.9M8.5 6.9 10.3 5h3.2M11.7 3.2 13.5 5l-1.8 1.8" fill="none" stroke="currentColor" strokeWidth="1.35" strokeLinecap="square" />
  </svg>
)
const CloseIcon = () => (
  <svg className="ico" viewBox="0 0 16 16" aria-hidden="true">
    <path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="square" />
  </svg>
)

/* ---------- small shared primitives ---------- */
const pad2 = n => String(n).padStart(2, '0')
const genresOf = c => c.genres.slice(0, 3).join(', ')
const fmtT = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`
const fmtDelta = d => `${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(3)}`
const fmtSigned = (v, digits = 1, unit = '') => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}${unit}`
const fmtPct = p => `p${Math.round(p)}`

function PlayButton({ audio, i, C, size = 'sm' }) {
  const on = audio.idx === i && (audio.playing || audio.loading)
  return (
    <button
      type="button"
      className={`play ${size} ${on ? 'on' : ''}`}
      aria-label={`${on ? 'Pause' : 'Play'} track #${i + 1}`}
      onClick={e => {
        e.stopPropagation()
        audio.toggle(i, C[i].id)
      }}
    >
      {audio.idx === i && audio.loading ? <span className="spin" aria-hidden="true" /> : on ? <PauseIcon /> : <PlayIcon />}
    </button>
  )
}

function Seg({ value, options, onChange, label, compact = false }) {
  return (
    <div className={`seg ${compact ? 'compact' : ''}`} role="group" aria-label={label}>
      {options.map(([v, t]) => (
        <button key={v} type="button" aria-pressed={value === v} onClick={() => onChange(v)}>
          {t}
        </button>
      ))}
    </div>
  )
}

function SpotifyLink({ sp }) {
  if (!sp) return null
  return (
    <a className="sp" href={`https://open.spotify.com/track/${sp}`} target="_blank" rel="noopener noreferrer">
      Spotify ↗
    </a>
  )
}

/* ---------- hook: close on outside click or Escape ---------- */
function useDismiss(open, ref, onClose) {
  useEffect(() => {
    if (!open) return
    const onDown = e => {
      if (ref.current && !ref.current.contains(e.target)) onClose()
    }
    const onKey = e => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [open, ref, onClose])
}

/* ---------- app ---------- */
export default function App() {
  const [D, setD] = useState(null) // { M, C, JEV }
  const [err, setErr] = useState(null)
  const [model, setModel] = useState(null)
  const [instr, setInstr] = useState(START_INSTR)
  const [view, setView] = useState('after')
  const [scale, setScale] = useState('raw') // 'raw' | 'pct' | 'z'
  const [topView, setTopView] = useState('after')
  const [rankSort, setRankSort] = useState('after') // 'after' | 'before' | 'delta'
  const [na, setNa] = useState('off')
  const [thr, setThr] = useState(null)
  const [slots, setSlots] = useState([])
  const [hover, setHover] = useState(null)
  const [pin, setPin] = useState(null)
  const [anchorSlot, setAnchorSlot] = useState(0)
  const [tab, setTab] = useState('rank') // 'rank' | 'top'
  const [F, setF] = useState(null) // { f0, f1, gens, llm, key }
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [aboutOpen, setAboutOpen] = useState(false)
  const [pickerSlot, setPickerSlot] = useState(null) // slot index open in TrackPickerModal
  const [theme, setTheme] = useState('light')
  const [copied, setCopied] = useState(false)
  const audio = useAudio()

  // Hydrate theme preference cleanly after mount (SSR-safe)
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem('steercond-theme')
      const pref = saved || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')
      setTheme(pref)
    } catch {
      // keep light default
    }
  }, [])

  useEffect(() => {
    if (typeof document === 'undefined') return
    document.documentElement.dataset.theme = theme
    try {
      window.localStorage.setItem('steercond-theme', theme)
    } catch {
      // ignore
    }
  }, [theme])

  // Boot: load metadata, captions, JEV, and hydrate URL state
  useEffect(() => {
    Promise.all([getJson('meta.json'), getJson('captions.json')])
      .then(async ([M, C]) => {
        if (!M || !C) throw new Error('meta.json or captions.json is missing')
        const url = readUrlState()
        const validInstrs = M.instructions.map(x => x[0]).filter(x => x !== 'none')
        const initialModel =
          url.model && M.models.includes(url.model)
            ? url.model
            : M.models.includes('inbedder7b')
              ? 'inbedder7b'
              : M.models[0]
        const initialInstr = url.instr && validInstrs.includes(url.instr) ? url.instr : START_INSTR
        const defaultSlots = [0, 1, 2, 3, 4, 5, 6, 7].map(k => (k * 1237 + 11) % M.n)
        const initialSlots =
          url.slots && url.slots.every(i => i < M.n) ? url.slots : defaultSlots

        setD({ M, C, JEV: await getJev(M) })
        setModel(initialModel)
        setInstr(initialInstr)
        if (url.view) setView(url.view)
        if (url.scale) setScale(url.scale)
        if (url.na) setNa(url.na)
        if (url.tab) setTab(url.tab)
        setSlots(initialSlots)
      })
      .catch(e => setErr(e.message))
  }, [])

  // Sync URL query params as user explores
  useEffect(() => {
    if (!D || !model || !slots.length) return
    writeUrlState({ model, instr, view, scale, na, tab, slots })
  }, [D, model, instr, view, scale, na, tab, slots])

  // Keep anchorSlot in range and follow pinned matrix row
  useEffect(() => {
    if (pin && pin.r < slots.length) setAnchorSlot(pin.r)
  }, [pin, slots.length])

  useEffect(() => {
    if (slots.length && anchorSlot >= slots.length) setAnchorSlot(0)
  }, [slots.length, anchorSlot])

  // Load embeddings and diagnostics for (model, instr)
  useEffect(() => {
    if (!D || !model) return
    let live = true
    const { M } = D
    const want = (m, i) => ((M.gens[m] || []).includes(i) ? getJson(`gen/${m}/${i}.json`) : null)
    Promise.all([
      getFile(M, model, 'none'),
      getFile(M, model, instr),
      M.llm.includes(instr) ? getJson(`llm/${instr}.json`) : null,
      want('inbedder7b', instr),
      want('inbedder7b_na', instr),
    ])
      .then(([f0, f1, llm, g, gna]) => {
        if (live) {
          setF({ f0, f1, llm, gens: { inbedder7b: g, inbedder7b_na: gna }, key: `${model}/${instr}` })
          setPin(null)
        }
      })
      .catch(e => setErr(e.message))
    return () => {
      live = false
    }
  }, [D, model, instr])

  const M = D?.M
  const C = D?.C
  const N = M?.n
  const K = M?.k
  const DIM = M?.dim
  const instrList = useMemo(() => (M ? M.instructions.filter(x => x[0] !== 'none') : []), [M])

  // Global keyboard shortcuts: [ / ] cycle instructions, Cmd/Ctrl+K or / opens palette, Space toggles audio, Esc unpins
  useEffect(() => {
    if (!M) return
    const order = instrList.map(x => x[0])
    const onKey = e => {
      const inField = !!e.target.closest?.('input, textarea, select, [contenteditable]')
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setPaletteOpen(v => !v)
        return
      }
      if (inField) return
      if (e.key === '/') {
        e.preventDefault()
        setPaletteOpen(true)
      } else if (e.key === '[' || e.key === ']') {
        setInstr(cur => order[(order.indexOf(cur) + (e.key === ']' ? 1 : -1) + order.length) % order.length])
      } else if (e.key === 'Escape' && !paletteOpen && !aboutOpen && pickerSlot === null && pin) {
        setPin(null)
      } else if (e.key === ' ' && !e.target.closest?.('button, a') && audio.idx !== null) {
        e.preventDefault()
        audio.toggleCurrent()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [M, instrList, paletteOpen, aboutOpen, pickerSlot, pin, audio.idx])

  const ready = Boolean(D && F && F.key === `${model}/${instr}`)

  // Empirical pairwise distributions & shared KDE curves (computed in <2ms & cached on F.f0 / F.f1)
  const dists = useMemo(() => {
    if (!ready) return null
    const d0 = getDist(F.f0, N, DIM)
    const d1 = getDist(F.f1, N, DIM)
    return { d0, d1, kde: buildKdePair(d0, d1) }
  }, [ready, F, N, DIM])

  /* N/A computation */
  const jevRow = useMemo(() => (D?.JEV && M?.jev_order ? M.jev_order.indexOf(instr) : -1), [D, M, instr])
  const jevP = i => (jevRow < 0 ? null : D.JEV[jevRow * N + i] / 255)
  const appSim = i => (F?.f1?.app ? deq(F.f1.app[i], -1, 1) : null)

  useEffect(() => {
    if (!ready || !F.f1.app) return setThr(null)
    const v = Array.from(F.f1.app, q => deq(q, -1, 1)).sort((x, y) => y - x)
    let rate = 0.1
    if (jevRow >= 0) {
      let c = 0
      for (let i = 0; i < N; i++) c += D.JEV[jevRow * N + i] < 128
      rate = c / N
    }
    setThr(v[Math.min(N - 1, Math.max(0, Math.round(rate * N) - 1))])
  }, [ready, F, jevRow, N, D])

  const isNA = i => {
    if (!ready || na === 'off') return false
    if (na === 'jev') {
      const p = jevP(i)
      return p !== null && p < 0.5
    }
    if (na === 'anchor') {
      const a = appSim(i)
      return a !== null && thr !== null && a >= thr
    }
    if (na === 'none') return !!F.gens.inbedder7b_na && /^none\b/i.test(F.gens.inbedder7b_na[i])
    if (na === 'llm') return !!F.llm && NOT_MENTIONED.test(F.llm[i])
    return false
  }

  const naCount = useMemo(() => {
    if (!ready || na === 'off') return 0
    let c = 0
    for (let i = 0; i < N; i++) c += isNA(i)
    return c
  }, [ready, na, thr, F, N])

  const avail = D
    ? {
        jev: !!D.JEV,
        anchor: Object.values(M.files).some(f => f.app),
        none: !!(M.gens.inbedder7b_na || []).length,
        llm: !!M.llm.length,
      }
    : {}

  if (err) {
    return (
      <div className="boot">
        <p>Could not load probe data: {err}</p>
      </div>
    )
  }
  if (!D) {
    return (
      <div className="boot">
        <span className="spin" aria-hidden="true" />
        <p>Loading the probe…</p>
      </div>
    )
  }

  const I = M.instructions.find(x => x[0] === instr)
  const instrPos = instrList.findIndex(x => x[0] === instr)
  const stepInstr = delta => {
    const next = instrList[(instrPos + delta + instrList.length) % instrList.length]
    if (next) setInstr(next[0])
  }
  const info = key => M.files[`${model}/${key}`]
  const sim = (f, a, b) => cell(f, DIM, a, b)

  function copyLink() {
    if (typeof navigator === 'undefined' || !navigator.clipboard) return
    navigator.clipboard.writeText(window.location.href).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    }).catch(() => {})
  }

  function renderFacts(i) {
    if (!ready) return null
    const p = jevP(i)
    const a = appSim(i)
    const g = model.startsWith('inbedder') ? F.gens[model] : null
    const naFlag = isNA(i)
    if (!naFlag && !g && !F.llm && p === null && a === null) return null
    return (
      <dl className="facts">
        {naFlag && (
          <div className="fact-na">
            <dt>Status</dt>
            <dd>Not applicable to this instruction</dd>
          </div>
        )}
        {g && (
          <div>
            <dt>InBedder</dt>
            <dd>{trimLoop(g[i])}</dd>
          </div>
        )}
        {F.llm && (
          <div>
            <dt>LLM extract</dt>
            <dd>{F.llm[i]}</dd>
          </div>
        )}
        {p !== null && (
          <div>
            <dt>P(answerable)</dt>
            <dd className="num">{p.toFixed(2)}</dd>
          </div>
        )}
        {a !== null && (
          <div>
            <dt>Null-caption sim</dt>
            <dd className="num">{a.toFixed(2)}</dd>
          </div>
        )}
      </dl>
    )
  }

  const activePair = pin || hover

  return (
    <div className={`shell ${audio.idx !== null ? 'has-audio' : ''}`}>
      <a className="skip-link" href="#workspace">
        Skip to workspace
      </a>

      <TopBar
        M={M}
        model={model}
        setModel={setModel}
        na={na}
        setNa={setNa}
        avail={avail}
        naCount={naCount}
        thr={thr}
        setThr={setThr}
        fi={info(instr)}
        hasApp={!!F?.f1?.app && ready}
        theme={theme}
        toggleTheme={() => setTheme(t => (t === 'dark' ? 'light' : 'dark'))}
        copied={copied}
        copyLink={copyLink}
        openAbout={() => setAboutOpen(true)}
      />

      <main id="workspace" className="page">
        <section className="hero" aria-live="polite">
          <div className="hero-main">
            <div className="hero-meta">
              <span className="kind-pill">{kindOf(I[3])}</span>
              <span className="hero-sub-sep" aria-hidden="true">/</span>
              <span className="num hero-idx">
                {pad2(instrPos + 1)} of {pad2(instrList.length)}
              </span>
              {!ready && <span className="loading-note">Updating embeddings…</span>}
            </div>
            <button
              type="button"
              className="hero-trigger"
              aria-haspopup="dialog"
              aria-expanded={paletteOpen}
              onClick={() => setPaletteOpen(true)}
            >
              <h1>{I[1]}</h1>
              <ChevronIcon className="hero-chev" />
            </button>
            <p className="hero-question">{I[2]}</p>
          </div>

          <div className="hero-controls">
            <div className="stepper" role="group" aria-label="Step through instructions">
              <button type="button" className="step-btn" aria-label="Previous instruction ([)" title="Previous instruction ([)" onClick={() => stepInstr(-1)}>
                <ArrowLeftIcon />
              </button>
              <button type="button" className="step-btn" aria-label="Next instruction (])" title="Next instruction (])" onClick={() => stepInstr(1)}>
                <ArrowRightIcon />
              </button>
            </div>
            <button type="button" className="cmd-btn" onClick={() => setPaletteOpen(true)}>
              <SearchIcon />
              <span>Instructions</span>
              <kbd>/</kbd>
            </button>
          </div>
        </section>

        <section className="workspace-split" aria-label="Similarity matrix and pair inspector">
          <div className="matrix-pane">
            <div className="pane-bar">
              <div className="pane-controls">
                <Seg
                  label="Matrix view"
                  value={view}
                  onChange={setView}
                  options={[
                    ['before', 'Plain'],
                    ['after', 'Instructed'],
                    ['delta', 'Change'],
                  ]}
                />
                <Seg
                  compact
                  label="Similarity scale"
                  value={scale}
                  onChange={setScale}
                  options={[
                    ['raw', 'Cosine'],
                    ['pct', 'Pct'],
                    ['z', 'Z'],
                  ]}
                />
              </div>
              {ready && (
                <Legend view={view} scale={scale} fi={info(view === 'before' ? 'none' : instr)} theme={theme} />
              )}
            </div>

            <div className="matrix-scroller">
              <div className="board">
                <Slots
                  C={C}
                  slots={slots}
                  setSlots={setSlots}
                  act={activePair}
                  audio={audio}
                  setPin={setPin}
                  anchorSlot={anchorSlot}
                  onSelectAnchor={setAnchorSlot}
                  onOpenPicker={setPickerSlot}
                />
                {ready ? (
                  <Grid
                    slots={slots}
                    view={view}
                    scale={scale}
                    dists={dists}
                    F={F}
                    sim={sim}
                    isNA={isNA}
                    info={info}
                    instr={instr}
                    pin={pin}
                    setPin={setPin}
                    setHover={setHover}
                    act={activePair}
                    theme={theme}
                  />
                ) : (
                  <div className="grid-wait">
                    <span className="spin" aria-hidden="true" />
                  </div>
                )}
              </div>
            </div>

            <div className="matrix-foot">
              <div className="foot-actions">
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => setSlots([...slots, Math.floor(Math.random() * N)])}
                >
                  + Add track
                </button>
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => {
                    setSlots(slots.map(() => Math.floor(Math.random() * N)))
                    setPin(null)
                    setHover(null)
                  }}
                >
                  <ShuffleIcon />
                  <span>Shuffle {slots.length}</span>
                </button>
              </div>
              <span className="foot-stat num">
                {slots.length} / {N.toLocaleString()} tracks
              </span>
            </div>
          </div>

          <PairInspector
            ready={ready}
            C={C}
            slots={slots}
            act={activePair}
            pinned={!!pin}
            unpin={() => setPin(null)}
            F={F}
            dists={dists}
            scale={scale}
            sim={sim}
            info={info}
            instr={instr}
            model={model}
            na={na}
            naCount={naCount}
            N={N}
            renderFacts={renderFacts}
            audio={audio}
          />
        </section>

        {ready && (
          <Analysis
            C={C}
            K={K}
            N={N}
            F={F}
            dists={dists}
            scale={scale}
            slots={slots}
            anchorSlot={anchorSlot}
            setAnchorSlot={setAnchorSlot}
            instr={instr}
            I={I}
            tab={tab}
            setTab={setTab}
            topView={topView}
            setTopView={setTopView}
            rankSort={rankSort}
            setRankSort={setRankSort}
            sim={sim}
            info={info}
            renderFacts={renderFacts}
            audio={audio}
          />
        )}
      </main>

      {paletteOpen && (
        <InstrPalette
          M={M}
          instr={instr}
          setInstr={iid => {
            setInstr(iid)
            setPaletteOpen(false)
          }}
          close={() => setPaletteOpen(false)}
        />
      )}

      {pickerSlot !== null && slots[pickerSlot] !== undefined && (
        <TrackPickerModal
          C={C}
          slotNum={pickerSlot + 1}
          currentIdx={slots[pickerSlot]}
          audio={audio}
          onChoose={trackIdx => {
            setSlots(prev => prev.map((x, k) => (k === pickerSlot ? trackIdx : x)))
            setPickerSlot(null)
          }}
          close={() => setPickerSlot(null)}
        />
      )}

      {aboutOpen && <AboutDrawer M={M} N={N} close={() => setAboutOpen(false)} />}

      {audio.idx !== null && <NowPlaying audio={audio} C={C} theme={theme} />}
    </div>
  )
}

/* ---------- Top Utility Bar ---------- */
function TopBar({
  M,
  model,
  setModel,
  na,
  setNa,
  avail,
  naCount,
  thr,
  setThr,
  fi,
  hasApp,
  theme,
  toggleTheme,
  copied,
  copyLink,
  openAbout,
}) {
  const [teacherOpen, setTeacherOpen] = useState(false)
  const [naOpen, setNaOpen] = useState(false)
  const teacherRef = useRef(null)
  const naRef = useRef(null)

  useDismiss(teacherOpen, teacherRef, () => setTeacherOpen(false))
  useDismiss(naOpen, naRef, () => setNaOpen(false))

  const activeNaLabel = NA_MODES.find(x => x[0] === na)?.[1] || 'Off'
  const fmt = x => (x == null ? '–' : x.toFixed(2))

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">Conditional Similarity Probe</span>
        </div>

        {/* Inline teacher switcher on wide viewports */}
        <div className="teacher-inline" role="group" aria-label="Teacher model">
          {M.models.map(k => (
            <button
              key={k}
              type="button"
              className="teacher-tab"
              aria-pressed={k === model}
              title={MODELS[k]?.[1]}
              onClick={() => setModel(k)}
            >
              {MODELS[k]?.[0] || k}
            </button>
          ))}
        </div>

        {/* Compact teacher dropdown on narrow viewports */}
        <div className="popover-wrap teacher-compact" ref={teacherRef}>
          <button
            type="button"
            className="util-btn"
            aria-haspopup="listbox"
            aria-expanded={teacherOpen}
            onClick={() => setTeacherOpen(v => !v)}
          >
            <span className="util-k">Teacher</span>
            <span className="util-v">{MODELS[model]?.[0] || model}</span>
            <ChevronIcon />
          </button>
          {teacherOpen && (
            <div className="popover popover-left" role="listbox" aria-label="Teacher model">
              {M.models.map(k => (
                <button
                  key={k}
                  type="button"
                  role="option"
                  className="pop-option"
                  aria-selected={k === model}
                  onClick={() => {
                    setModel(k)
                    setTeacherOpen(false)
                  }}
                >
                  <span className="pop-title">{MODELS[k]?.[0] || k}</span>
                  <span className="pop-desc">{MODELS[k]?.[1]}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="topbar-right">
          {/* N/A Filter Popover */}
          <div className="popover-wrap" ref={naRef}>
            <button
              type="button"
              className={`util-btn ${na !== 'off' ? 'active' : ''}`}
              aria-haspopup="dialog"
              aria-expanded={naOpen}
              onClick={() => setNaOpen(v => !v)}
            >
              <span className="util-k">N/A</span>
              <span className="util-v">{activeNaLabel}</span>
              {na !== 'off' && <span className="util-count num">{naCount.toLocaleString()}</span>}
              <ChevronIcon />
            </button>

            {naOpen && (
              <div className="popover popover-right na-pop" role="dialog" aria-label="Not applicable filter">
                <div className="pop-head">
                  <span>Not applicable filter</span>
                  {na !== 'off' && <span className="num pop-badge">{naCount.toLocaleString()} masked</span>}
                </div>
                <div className="pop-list">
                  {NA_MODES.map(([v, t, desc]) => {
                    const off = v !== 'off' && !avail[v]
                    return (
                      <button
                        key={v}
                        type="button"
                        className="pop-option"
                        aria-pressed={na === v}
                        disabled={off}
                        onClick={() => setNa(v)}
                      >
                        <span className="pop-title">{t}</span>
                        <span className="pop-desc">{off ? 'Not computed for this dataset' : desc}</span>
                      </button>
                    )
                  })}
                </div>

                {na === 'anchor' && hasApp && thr !== null && (
                  <label className="slider">
                    <span className="slider-row">
                      <span>Null-caption threshold</span>
                      <b className="num">{thr.toFixed(3)}</b>
                    </span>
                    <input
                      type="range"
                      min={fi.anchor_lo}
                      max={fi.anchor_hi}
                      step="0.001"
                      value={thr}
                      onChange={e => setThr(+e.target.value)}
                    />
                  </label>
                )}

                <div className="pop-metrics">
                  <div className="pop-metrics-title">N/A detection AUROC</div>
                  <dl className="mini">
                    <div>
                      <dt>Confidence vs JEV</dt>
                      <dd className="num">{fmt(fi?.auroc_anchor_vs_jev)}</dd>
                    </div>
                    <div>
                      <dt>Confidence vs LLM</dt>
                      <dd className="num">{fmt(fi?.auroc_anchor_vs_llm)}</dd>
                    </div>
                    <div>
                      <dt>JEV vs LLM</dt>
                      <dd className="num">{fmt(fi?.auroc_jev_vs_llm)}</dd>
                    </div>
                  </dl>
                </div>
              </div>
            )}
          </div>

          <button type="button" className="util-btn" onClick={copyLink} aria-label="Copy shareable link">
            <LinkIcon />
            <span className="hide-sm">{copied ? 'Copied' : 'Share'}</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          >
            {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          </button>

          <button type="button" className="util-btn" onClick={openAbout}>
            About
          </button>
        </div>
      </div>
    </header>
  )
}

/* ---------- Command Palette for Instructions ---------- */
function InstrPalette({ M, instr, setInstr, close }) {
  const [q, setQ] = useState('')
  const [activeIdx, setActiveIdx] = useState(0)
  const inputRef = useRef(null)
  const listRef = useRef(null)

  const filtered = useMemo(() => {
    const query = q.trim().toLowerCase()
    return M.instructions.filter(x => {
      if (x[0] === 'none') return false
      if (!query) return true
      return `${x[1]} ${x[2]} ${SHORT[x[0]] || ''} ${kindOf(x[3])}`.toLowerCase().includes(query)
    })
  }, [M, q])

  const grouped = useMemo(() => {
    const map = []
    const byKind = new Map()
    filtered.forEach((x, flatIdx) => {
      const k = kindOf(x[3])
      if (!byKind.has(k)) {
        const arr = []
        byKind.set(k, arr)
        map.push([k, arr])
      }
      byKind.get(k).push({ item: x, flatIdx })
    })
    return map
  }, [filtered])

  useEffect(() => {
    setActiveIdx(0)
  }, [q])

  useEffect(() => {
    inputRef.current?.focus()
    const onKey = e => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [close])

  useEffect(() => {
    const activeEl = listRef.current?.querySelector(`[data-flat-idx="${activeIdx}"]`)
    activeEl?.scrollIntoView({ block: 'nearest' })
  }, [activeIdx])

  return (
    <div className="modal-scrim" onMouseDown={e => e.target === e.currentTarget && close()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Choose instruction">
        <div className="palette-input-row">
          <SearchIcon />
          <input
            ref={inputRef}
            type="text"
            value={q}
            placeholder="Filter 30 musical instructions…"
            aria-label="Filter musical instructions"
            onChange={e => setQ(e.target.value)}
            onKeyDown={e => {
              if (!filtered.length) return
              if (e.key === 'ArrowDown') {
                e.preventDefault()
                setActiveIdx(i => (i + 1) % filtered.length)
              } else if (e.key === 'ArrowUp') {
                e.preventDefault()
                setActiveIdx(i => (i - 1 + filtered.length) % filtered.length)
              } else if (e.key === 'Enter') {
                e.preventDefault()
                setInstr(filtered[activeIdx][0])
              }
            }}
          />
          <button type="button" className="icon-btn sm" aria-label="Close instruction picker" onClick={close}>
            <CloseIcon />
          </button>
        </div>

        <div className="palette-list" ref={listRef} role="listbox" aria-label="Instructions">
          {grouped.map(([group, rows]) => (
            <div key={group} className="palette-group">
              <div className="palette-group-title">{group}</div>
              {rows.map(({ item: x, flatIdx }) => (
                <button
                  key={x[0]}
                  type="button"
                  role="option"
                  data-flat-idx={flatIdx}
                  aria-selected={x[0] === instr}
                  className={`palette-item ${flatIdx === activeIdx ? 'focused' : ''}`}
                  onMouseEnter={() => setActiveIdx(flatIdx)}
                  onClick={() => setInstr(x[0])}
                >
                  <div className="palette-item-top">
                    <span className="palette-title">{x[1]}</span>
                    <span className="palette-short">{SHORT[x[0]] || ''}</span>
                  </div>
                  <span className="palette-q">{x[2]}</span>
                </button>
              ))}
            </div>
          ))}
          {!filtered.length && <p className="palette-empty">No instruction matches “{q}”.</p>}
        </div>

        <div className="palette-foot">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> navigate
          </span>
          <span>
            <kbd>↵</kbd> select
          </span>
          <span>
            <kbd>[</kbd> <kbd>]</kbd> step anytime
          </span>
        </div>
      </div>
    </div>
  )
}

/* ---------- Legend ---------- */
function Legend({ view, scale, fi, theme }) {
  if (!fi) return null
  const pal = PALETTE[theme] || PALETTE.light
  const delta = view === 'delta'
  const bg = delta
    ? `linear-gradient(90deg, rgb(${pal.loss}), rgb(${pal.zero}), rgb(${pal.gain}))`
    : `linear-gradient(90deg, rgb(${pal.zero}), rgb(${pal.high}))`

  let loLbl
  let hiLbl
  let title
  if (scale === 'pct') {
    loLbl = delta ? '−65' : '0%'
    hiLbl = delta ? '+65' : '100%'
    title = delta
      ? 'Shift in empirical percentile rank (Instructed − Plain)'
      : 'Empirical percentile across pairwise similarities for this lens'
  } else if (scale === 'z') {
    loLbl = delta ? '−3σ' : '−2.5σ'
    hiLbl = delta ? '+3σ' : '+2.5σ'
    title = delta
      ? 'Shift in standard deviations (z₁ − z₀)'
      : 'Standard deviations from the distribution mean'
  } else {
    const m = delta ? Math.max(Math.abs(fi.dlo), Math.abs(fi.dhi)) : 0
    loLbl = delta ? `−${m.toFixed(2)}` : fi.lo.toFixed(2)
    hiLbl = delta ? `+${m.toFixed(2)}` : fi.hi.toFixed(2)
    title = delta
      ? 'Raw change in cosine similarity from adding the instruction'
      : 'Raw cosine range across the dataset'
  }

  return (
    <div className="legend" title={title}>
      <span className="num">{loLbl}</span>
      <i style={{ background: bg }} aria-hidden="true" />
      <span className="num">{hiLbl}</span>
    </div>
  )
}

/* ---------- Track Specimen Rail ---------- */
function Slots({ C, slots, setSlots, act, audio, setPin, anchorSlot, onSelectAnchor, onOpenPicker }) {
  return (
    <div className="slots">
      <div className="slots-head">
        <span>Tracks</span>
        <span className="slots-hint">Click to swap</span>
      </div>
      {slots.map((idx, r) => (
        <SlotRow
          key={r}
          C={C}
          idx={idx}
          r={r}
          n={slots.length}
          act={act}
          isAnchor={anchorSlot === r}
          audio={audio}
          onSelectAnchor={() => onSelectAnchor(r)}
          onOpenPicker={() => onOpenPicker(r)}
          set={i => setSlots(slots.map((x, k) => (k === r ? i : x)))}
          remove={() => {
            setSlots(slots.filter((_, k) => k !== r))
            setPin(null)
          }}
        />
      ))}
    </div>
  )
}

function SlotRow({ C, idx, r, n, act, isAnchor, audio, onSelectAnchor, onOpenPicker, set, remove }) {
  const isRow = act && act.r === r
  const isCol = act && act.c === r
  const cls = isRow ? 'row-on' : isCol ? 'col-on' : ''

  return (
    <div className={`slot ${cls}`}>
      <button
        type="button"
        className={`slot-idx num ${isAnchor ? 'anchor' : ''}`}
        title={`Use track ${pad2(r + 1)} as ranking anchor`}
        aria-label={`Set row ${r + 1} as anchor track`}
        onClick={onSelectAnchor}
      >
        {pad2(r + 1)}
      </button>

      <PlayButton audio={audio} i={idx} C={C} />

      <button
        type="button"
        className="slot-specimen"
        aria-haspopup="dialog"
        title={C[idx].caption}
        onClick={onOpenPicker}
      >
        <span className="slot-cap">{C[idx].caption}</span>
        <span className="slot-meta">
          <span className="num">#{idx + 1}</span> · {genresOf(C[idx])}
        </span>
      </button>

      <div className="slot-acts">
        <button
          type="button"
          className="slot-act-btn"
          title="Swap for random track"
          aria-label={`Randomize track ${r + 1}`}
          onClick={() => set(Math.floor(Math.random() * C.length))}
        >
          <ShuffleIcon />
        </button>
        {n > 2 && (
          <button
            type="button"
            className="slot-act-btn"
            title="Remove track"
            aria-label={`Remove track ${r + 1}`}
            onClick={remove}
          >
            <CloseIcon />
          </button>
        )}
      </div>
    </div>
  )
}

/* ---------- Track Finder Modal (Zero-Clipping Replacement Picker) ---------- */
function TrackPickerModal({ C, slotNum, currentIdx, audio, onChoose, close }) {
  const [q, setQ] = useState('')
  const [sel, setSel] = useState(0)
  const inputRef = useRef(null)
  const listRef = useRef(null)

  const hits = useMemo(() => {
    if (!q.trim()) {
      return Array.from({ length: 12 }, (_, k) => (currentIdx + k * 137 + 1) % C.length)
    }
    return search(C, q)
  }, [q, C, currentIdx])

  useEffect(() => {
    setSel(0)
  }, [q])

  useEffect(() => {
    inputRef.current?.focus()
    const onKey = e => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [close])

  useEffect(() => {
    const el = listRef.current?.querySelector(`[data-hit-idx="${sel}"]`)
    el?.scrollIntoView({ block: 'nearest' })
  }, [sel])

  return (
    <div className="modal-scrim" onMouseDown={e => e.target === e.currentTarget && close()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label={`Replace track ${slotNum}`}>
        <div className="palette-input-row">
          <SearchIcon />
          <input
            ref={inputRef}
            type="text"
            value={q}
            placeholder={`Replace slot ${pad2(slotNum)} — search 2,000 tracks by words, genre, or #id…`}
            aria-label={`Search replacement for slot ${slotNum}`}
            onChange={e => setQ(e.target.value)}
            onKeyDown={e => {
              if (!hits.length) return
              if (e.key === 'ArrowDown') {
                e.preventDefault()
                setSel(s => (s + 1) % hits.length)
              } else if (e.key === 'ArrowUp') {
                e.preventDefault()
                setSel(s => (s - 1 + hits.length) % hits.length)
              } else if (e.key === 'Enter') {
                e.preventDefault()
                onChoose(hits[sel])
              }
            }}
          />
          <button type="button" className="icon-btn sm" aria-label="Close track finder" onClick={close}>
            <CloseIcon />
          </button>
        </div>

        <div className="palette-list" ref={listRef} role="listbox" aria-label="Matching tracks">
          {!q.trim() && <div className="palette-group-title">Suggestions</div>}
          {hits.length ? (
            hits.map((i, k) => (
              <div
                key={i}
                data-hit-idx={k}
                className={`track-hit-row ${k === sel ? 'focused' : ''} ${i === currentIdx ? 'current' : ''}`}
                onMouseEnter={() => setSel(k)}
              >
                <PlayButton audio={audio} i={i} C={C} />
                <button type="button" role="option" aria-selected={i === currentIdx} className="track-hit-btn" onClick={() => onChoose(i)}>
                  <span className="slot-hit-meta">
                    <span className="num">#{i + 1}</span> · {genresOf(C[i])}
                  </span>
                  <span className="slot-hit-cap">{C[i].caption}</span>
                </button>
              </div>
            ))
          ) : (
            <p className="palette-empty">No track matches every word in “{q}”.</p>
          )}
        </div>

        <div className="palette-foot">
          <span>
            <kbd>↑</kbd> <kbd>↓</kbd> navigate
          </span>
          <span>
            <kbd>↵</kbd> select track
          </span>
          <span>Click play to preview before swapping</span>
        </div>
      </div>
    </div>
  )
}

/* ---------- Similarity Matrix Grid ---------- */
function Grid({ slots, view, scale, dists, F, sim, isNA, info, instr, pin, setPin, setHover, act, theme }) {
  const gridRef = useRef(null)
  const n = slots.length
  const delta = view === 'delta'
  const fi = info(view === 'before' ? 'none' : instr)
  const pal = PALETTE[theme] || PALETTE.light
  const d0 = dists?.d0
  const d1 = dists?.d1

  const cellMetrics = (a, b) => {
    const raw0 = sim(F.f0, a, b)
    const raw1 = sim(F.f1, a, b)
    if (scale === 'pct' && d0 && d1) {
      const p0 = pctOf(d0, raw0)
      const p1 = pctOf(d1, raw1)
      if (delta) {
        const dp = p1 - p0
        const t = Math.max(-1, Math.min(1, dp / 65))
        return {
          col: t >= 0 ? mix(pal.zero, pal.gain, t) : mix(pal.zero, pal.loss, -t),
          txt: `${dp >= 0 ? '+' : '−'}${Math.round(Math.abs(dp))}`,
          desc: `percentile shift ${dp >= 0 ? '+' : '−'}${Math.round(Math.abs(dp))}, cosine ${raw0.toFixed(2)} to ${raw1.toFixed(2)}`,
        }
      }
      const p = view === 'before' ? p0 : p1
      const t = Math.max(0, Math.min(1, p / 100))
      return {
        col: mix(pal.zero, pal.high, t),
        txt: `${Math.round(p)}%`,
        desc: `${Math.round(p)}th percentile, cosine ${(view === 'before' ? raw0 : raw1).toFixed(3)}`,
      }
    }
    if (scale === 'z' && d0 && d1) {
      const z0 = zOf(d0, raw0)
      const z1 = zOf(d1, raw1)
      if (delta) {
        const dz = z1 - z0
        const t = Math.max(-1, Math.min(1, dz / 3))
        return {
          col: t >= 0 ? mix(pal.zero, pal.gain, t) : mix(pal.zero, pal.loss, -t),
          txt: fmtSigned(dz, 1),
          desc: `z-score shift ${fmtSigned(dz, 2, ' sigma')}, cosine ${raw0.toFixed(2)} to ${raw1.toFixed(2)}`,
        }
      }
      const z = view === 'before' ? z0 : z1
      const t = Math.max(0, Math.min(1, (z + 2.5) / 5))
      return {
        col: mix(pal.zero, pal.high, t),
        txt: fmtSigned(z, 1),
        desc: `${fmtSigned(z, 2, ' sigma')}, cosine ${(view === 'before' ? raw0 : raw1).toFixed(3)}`,
      }
    }
    if (delta) {
      const dv = raw1 - raw0
      const m = Math.max(Math.abs(fi.dlo), Math.abs(fi.dhi)) || 1
      const t = Math.max(-1, Math.min(1, dv / m))
      return {
        col: t >= 0 ? mix(pal.zero, pal.gain, t) : mix(pal.zero, pal.loss, -t),
        txt: (dv >= 0 ? '+' : '−') + Math.abs(dv).toFixed(2).slice(1),
        desc: `cosine change ${fmtDelta(dv)}`,
      }
    }
    const v = view === 'before' ? raw0 : raw1
    const span = fi.hi - fi.lo || 1
    const t = Math.max(0, Math.min(1, (v - fi.lo) / span))
    return {
      col: mix(pal.zero, pal.high, t),
      txt: v.toFixed(2),
      desc: `cosine ${v.toFixed(3)}`,
    }
  }

  function moveFocus(r, c, dr, dc) {
    let nr = r + dr
    let nc = c + dc
    while (nr >= 0 && nr < n && nc >= 0 && nc < n) {
      if (nc < nr && slots[nr] !== slots[nc]) {
        const target = gridRef.current?.querySelector(`button[data-r="${nr}"][data-c="${nc}"]`)
        if (target) {
          target.focus()
          return
        }
      }
      nr += dr
      nc += dc
    }
  }

  const cells = []
  for (let c = 0; c < n; c++) {
    cells.push(
      <div key={`h${c}`} className={`col-h num ${act && act.c === c ? 'on' : ''}`}>
        {pad2(c + 1)}
      </div>
    )
  }

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const key = `${r}-${c}`
      if (c > r) {
        cells.push(<div key={key} className="c-empty" aria-hidden="true" />)
        continue
      }
      if (slots[r] === slots[c]) {
        cells.push(
          <div key={key} className="c-diag" aria-hidden="true">
            <span />
          </div>
        )
        continue
      }

      const pinned = Boolean(pin && pin.r === r && pin.c === c)
      const inCross = Boolean(act && (act.r === r || act.c === c) && !(act.r === r && act.c === c))
      const naCell = isNA(slots[r]) || isNA(slots[c])

      const onKeyDown = e => {
        if (e.key === 'ArrowUp') {
          e.preventDefault()
          moveFocus(r, c, -1, 0)
        } else if (e.key === 'ArrowDown') {
          e.preventDefault()
          moveFocus(r, c, 1, 0)
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault()
          moveFocus(r, c, 0, -1)
        } else if (e.key === 'ArrowRight') {
          e.preventDefault()
          moveFocus(r, c, 0, 1)
        }
      }

      if (naCell) {
        cells.push(
          <button
            key={key}
            type="button"
            data-r={r}
            data-c={c}
            aria-pressed={pinned}
            aria-label={`Tracks ${r + 1} and ${c + 1}, not applicable`}
            className={`c na ${pinned ? 'pin' : ''} ${inCross ? 'cross' : ''}`}
            onMouseEnter={() => setHover({ r, c })}
            onFocus={() => setHover({ r, c })}
            onClick={() => setPin(pinned ? null : { r, c })}
            onKeyDown={onKeyDown}
          >
            N/A
          </button>
        )
        continue
      }

      const { col, txt, desc } = cellMetrics(slots[r], slots[c])
      cells.push(
        <button
          key={key}
          type="button"
          data-r={r}
          data-c={c}
          aria-pressed={pinned}
          aria-label={`Tracks ${r + 1} and ${c + 1}, ${desc}`}
          className={`c num ${pinned ? 'pin' : ''} ${inCross ? 'cross' : ''}`}
          style={{ backgroundColor: `rgb(${col})`, color: cellInk(col, theme) }}
          onMouseEnter={() => setHover({ r, c })}
          onFocus={() => setHover({ r, c })}
          onClick={() => setPin(pinned ? null : { r, c })}
          onKeyDown={onKeyDown}
        >
          {txt}
        </button>
      )
    }
  }

  return (
    <div
      ref={gridRef}
      className="mgrid"
      style={{ gridTemplateColumns: `repeat(${n}, var(--cell))` }}
      onMouseLeave={() => setHover(null)}
    >
      {cells}
    </div>
  )
}

/* ---------- Dual-Point Shift Track (Plain -> Instructed) ---------- */
function ShiftTrack({ v0, v1, lo, hi }) {
  const span = hi - lo || 1
  const p0 = Math.max(0, Math.min(100, ((v0 - lo) / span) * 100))
  const p1 = Math.max(0, Math.min(100, ((v1 - lo) / span) * 100))
  const left = Math.min(p0, p1)
  const width = Math.max(1.5, Math.abs(p1 - p0))
  const up = v1 >= v0
  return (
    <div className="shift-track" aria-hidden="true">
      <div className="shift-rail" />
      <div className={`shift-seg ${up ? 'up' : 'down'}`} style={{ left: `${left}%`, width: `${width}%` }} />
      <span className="shift-dot plain" style={{ left: `${p0}%` }} />
      <span className={`shift-dot instr ${up ? 'up' : 'down'}`} style={{ left: `${p1}%` }} />
    </div>
  )
}

/* ---------- Dual-KDE Density Plot (Plain vs. Instructed Pairwise Cosine Distribution) ---------- */
function KdePlot({ dists, v0 = null, v1 = null, up = true }) {
  const paths = useMemo(() => {
    if (!dists?.kde) return null
    const { bins, y0, y1, maxY } = dists.kde
    const W = 320
    const padL = 6
    const padR = 6
    const padT = 10
    const baseY = 92
    const plotW = W - padL - padR
    const plotH = baseY - padT
    const toX = i => padL + (i / (bins - 1)) * plotW
    const toY = v => baseY - (v / maxY) * plotH

    const build = ys => {
      let line = ''
      for (let i = 0; i < bins; i++) {
        line += `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(ys[i]).toFixed(1)}`
      }
      const area = `${line}L${toX(bins - 1).toFixed(1)},${baseY}L${toX(0).toFixed(1)},${baseY}Z`
      return { line, area }
    }
    return {
      W,
      padL,
      padR,
      padT,
      baseY,
      plotW,
      plotH,
      plain: build(y0),
      instr: build(y1),
    }
  }, [dists])

  if (!paths || !dists?.kde) return null
  const { kde, d0, d1 } = dists
  const { W, padL, baseY, plotW, plotH } = paths
  const mapX = x => {
    const f = Math.max(0, Math.min(1, (x - kde.xMin) / kde.xSpan))
    return padL + f * plotW
  }
  const hasPair = v0 !== null && v1 !== null
  const x0 = hasPair ? mapX(v0) : null
  const x1 = hasPair ? mapX(v1) : null
  const y0Pt = hasPair ? baseY - kdeAt(kde, kde.y0, v0) * plotH : null
  const y1Pt = hasPair ? baseY - kdeAt(kde, kde.y1, v1) * plotH : null
  const midVal = (kde.xMin + kde.xMax) / 2

  return (
    <div className="kde-wrap">
      <div className="kde-legend">
        <span className="kde-key plain">
          <i aria-hidden="true" />
          Plain <span className="num">μ {d0.mean.toFixed(2)}</span>
        </span>
        <span className="kde-key instr">
          <i aria-hidden="true" />
          Instructed <span className="num">μ {d1.mean.toFixed(2)}</span>
        </span>
      </div>

      <svg
        className="kde-svg"
        viewBox={`0 0 ${W} 112`}
        role="img"
        aria-label="Pairwise cosine similarity distributions for plain versus instructed embeddings"
      >
        {/* Baseline */}
        <line x1={padL} y1={baseY} x2={padL + plotW} y2={baseY} className="kde-axis" />

        {/* Unconditional (Plain) KDE */}
        <path d={paths.plain.area} className="kde-area-plain" />
        <path d={paths.plain.line} className="kde-line-plain" />

        {/* Conditioned (Instructed) KDE */}
        <path d={paths.instr.area} className="kde-area-instr" />
        <path d={paths.instr.line} className="kde-line-instr" />

        {/* Mean reference ticks when idle */}
        {!hasPair && (
          <>
            <line x1={mapX(d0.mean)} y1={baseY - 4} x2={mapX(d0.mean)} y2={baseY + 4} className="kde-mean-plain" />
            <line x1={mapX(d1.mean)} y1={baseY - 5} x2={mapX(d1.mean)} y2={baseY + 4} className="kde-mean-instr" />
          </>
        )}

        {/* Active hovered / pinned pair projection onto both curves */}
        {hasPair && (
          <>
            <line
              x1={x0}
              y1={baseY}
              x2={x1}
              y2={baseY}
              className={`kde-shift ${up ? 'up' : 'down'}`}
            />
            <line x1={x0} y1={baseY} x2={x0} y2={y0Pt} className="kde-drop-plain" />
            <line x1={x1} y1={baseY} x2={x1} y2={y1Pt} className="kde-drop-instr" />
            <circle cx={x0} cy={y0Pt} r={3.6} className="kde-dot-plain" />
            <circle cx={x1} cy={y1Pt} r={4.2} className="kde-dot-instr" />
          </>
        )}

        {/* Axis labels */}
        <text x={padL} y={108} className="kde-tick" textAnchor="start">
          {kde.xMin.toFixed(2)}
        </text>
        <text x={W / 2} y={108} className="kde-tick" textAnchor="middle">
          {midVal.toFixed(2)}
        </text>
        <text x={W - padL} y={108} className="kde-tick" textAnchor="end">
          {kde.xMax.toFixed(2)}
        </text>
      </svg>
    </div>
  )
}

/* ---------- Docked Pair Inspector ---------- */
function PairInspector({
  ready,
  C,
  slots,
  act,
  pinned,
  unpin,
  F,
  dists,
  scale,
  sim,
  info,
  instr,
  model,
  na,
  naCount,
  N,
  renderFacts,
  audio,
}) {
  const fi1 = info(instr)

  if (!ready || !act || slots[act.r] === undefined || slots[act.c] === undefined) {
    return (
      <aside className="inspector inspector-idle" aria-label="Pair inspector">
        <div className="insp-head">
          <span className="insp-kicker">Pair inspector</span>
          <span className="insp-status">Distribution</span>
        </div>

        {dists && <KdePlot dists={dists} />}

        <p className="insp-prompt">
          Hover any matrix cell to project that pair onto both distributions, or click a cell to pin it for audio
          comparison.
        </p>

        {fi1 && dists && (
          <dl className="insp-summary">
            <div>
              <dt>Teacher</dt>
              <dd>{MODELS[model]?.[0] || model}</dd>
            </div>
            <div>
              <dt>Plain μ ± σ</dt>
              <dd className="num">
                {dists.d0.mean.toFixed(3)} ± {dists.d0.std.toFixed(3)}
              </dd>
            </div>
            <div>
              <dt>Instructed μ ± σ</dt>
              <dd className="num">
                {dists.d1.mean.toFixed(3)} ± {dists.d1.std.toFixed(3)}
              </dd>
            </div>
            <div>
              <dt>N/A mask</dt>
              <dd className="num">
                {na === 'off' ? 'Off' : `${naCount.toLocaleString()} / ${N.toLocaleString()}`}
              </dd>
            </div>
          </dl>
        )}
      </aside>
    )
  }

  const a = slots[act.r]
  const b = slots[act.c]
  const v0 = sim(F.f0, a, b)
  const v1 = sim(F.f1, a, b)
  const d = v1 - v0
  const p0 = dists ? pctOf(dists.d0, v0) : 50
  const p1 = dists ? pctOf(dists.d1, v1) : 50
  const dp = p1 - p0
  const z0 = dists ? zOf(dists.d0, v0) : 0
  const z1 = dists ? zOf(dists.d1, v1) : 0
  const dz = z1 - z0

  // Primary & secondary delta pills adapt cleanly to the selected scale
  const primaryUp = scale === 'pct' ? dp >= 0 : scale === 'z' ? dz >= 0 : d >= 0
  const primaryDelta =
    scale === 'pct'
      ? `${dp >= 0 ? '+' : '−'}${Math.round(Math.abs(dp))} pct`
      : scale === 'z'
        ? fmtSigned(dz, 2, 'σ')
        : fmtDelta(d)
  const secondaryDelta =
    scale === 'raw'
      ? `${dp >= 0 ? '+' : '−'}${Math.round(Math.abs(dp))} pct`
      : fmtDelta(d)

  return (
    <aside className={`inspector ${pinned ? 'pinned' : ''}`} aria-label="Pair inspector">
      <div className="insp-head">
        <span className="insp-kicker">
          Pair <span className="num">{pad2(act.r + 1)}</span> × <span className="num">{pad2(act.c + 1)}</span>
        </span>
        {pinned ? (
          <button type="button" className="insp-unpin" onClick={unpin}>
            Pinned · Release
          </button>
        ) : (
          <span className="insp-status">Click cell to pin</span>
        )}
      </div>

      <div className="insp-scores">
        <div className="insp-score-row">
          <div className="score-pair">
            <span className="score-lbl">Plain</span>
            <span className="num score-plain">{v0.toFixed(3)}</span>
            <span className="num score-sub">
              {fmtPct(p0)} · {fmtSigned(z0, 1, 'σ')}
            </span>
          </div>
          <span className="score-arrow" aria-hidden="true">→</span>
          <div className="score-pair">
            <span className="score-lbl">Instructed</span>
            <strong className="num score-instr">{v1.toFixed(3)}</strong>
            <span className="num score-sub">
              {fmtPct(p1)} · {fmtSigned(z1, 1, 'σ')}
            </span>
          </div>
          <div className="delta-stack">
            <span className={`delta ${primaryUp ? 'up' : 'down'}`}>{primaryDelta}</span>
            <span className="num delta-sub">{secondaryDelta}</span>
          </div>
        </div>

        <KdePlot dists={dists} v0={v0} v1={v1} up={dp >= 0} />
      </div>

      <div className="insp-tracks">
        {[
          [act.r, a, 'row'],
          [act.c, b, 'col'],
        ].map(([slotIdx, trackIdx, role]) => (
          <article key={`${role}-${trackIdx}`} className="insp-track">
            <div className="insp-track-head">
              <span className={`slot-chip ${role} num`}>{pad2(slotIdx + 1)}</span>
              <PlayButton audio={audio} i={trackIdx} C={C} />
              <span className="insp-track-meta">
                <span className="num">#{trackIdx + 1}</span> · {genresOf(C[trackIdx])}
              </span>
              <SpotifyLink sp={C[trackIdx].sp} />
            </div>
            <p className="insp-caption">{C[trackIdx].caption}</p>
            {renderFacts(trackIdx)}
          </article>
        ))}
      </div>
    </aside>
  )
}

/* ---------- Analysis Section: Unified Rank Shift & Nearest in Dataset ---------- */
function Analysis({
  C,
  K,
  N,
  F,
  dists,
  scale,
  slots,
  anchorSlot,
  setAnchorSlot,
  instr,
  I,
  tab,
  setTab,
  topView,
  setTopView,
  rankSort,
  setRankSort,
  sim,
  info,
  renderFacts,
  audio,
}) {
  const [expanded, setExpanded] = useState(() => new Set())
  const [anchorOpen, setAnchorOpen] = useState(false)

  const r = Math.min(anchorSlot, slots.length - 1)
  const a = slots[r]
  const i0 = info('none')
  const i1 = info(instr)
  const d0 = dists?.d0
  const d1 = dists?.d1
  const scaleLo = scale === 'pct' ? 0 : scale === 'z' ? -2.5 : Math.min(i0.lo, i1.lo)
  const scaleHi = scale === 'pct' ? 100 : scale === 'z' ? 2.5 : Math.max(i0.hi, i1.hi)

  const toggleExpand = id => {
    setExpanded(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  // Unified Rank Shift rows for the other tracks in the current matrix
  const rankRows = useMemo(() => {
    const pool = [...new Set(slots)].filter(b => b !== a)
    const o0 = [...pool].sort((x, y) => sim(F.f0, a, y) - sim(F.f0, a, x))
    const o1 = [...pool].sort((x, y) => sim(F.f1, a, y) - sim(F.f1, a, x))
    const r0 = new Map(o0.map((b, idx) => [b, idx + 1]))
    const r1 = new Map(o1.map((b, idx) => [b, idx + 1]))
    const rows = pool.map(b => {
      const s0 = sim(F.f0, a, b)
      const s1 = sim(F.f1, a, b)
      const p0 = d0 ? pctOf(d0, s0) : 50
      const p1 = d1 ? pctOf(d1, s1) : 50
      const z0 = d0 ? zOf(d0, s0) : 0
      const z1 = d1 ? zOf(d1, s1) : 0
      const m0 = scale === 'pct' ? p0 : scale === 'z' ? z0 : s0
      const m1 = scale === 'pct' ? p1 : scale === 'z' ? z1 : s1
      return {
        b,
        s0,
        s1,
        p0,
        p1,
        z0,
        z1,
        m0,
        m1,
        dm: m1 - m0,
        d: s1 - s0,
        rank0: r0.get(b),
        rank1: r1.get(b),
        move: r0.get(b) - r1.get(b),
      }
    })
    if (rankSort === 'before') rows.sort((x, y) => y.s0 - x.s0)
    else if (rankSort === 'delta') rows.sort((x, y) => Math.abs(y.dm) - Math.abs(x.dm))
    else rows.sort((x, y) => y.s1 - x.s1)
    return rows
  }, [slots, a, F, rankSort, scale, d0, d1])

  // Exact Top-10 nearest neighbors across all 2,000 tracks
  const topRows = useMemo(() => {
    if (tab !== 'top') return []
    const out = []
    if (topView === 'before') {
      for (let k = 0; k < K; k++) {
        const b = F.f0.idx[a * K + k]
        const s0 = deq(F.f0.sim[a * K + k], i0.lo, i0.hi)
        out.push({ rank: k + 1, b, score: s0, lohi: i0, d: null, was: null })
      }
    } else {
      const row0 = new Float32Array(N)
      for (let c = 0; c < N; c++) row0[c] = c === a ? -Infinity : sim(F.f0, a, c)
      for (let k = 0; k < K; k++) {
        const j = a * K + k
        const b = F.f1.idx[j]
        const s1 = deq(F.f1.sim[j], i1.lo, i1.hi)
        const s0 = row0[b]
        let was = 1
        for (let c = 0; c < N; c++) was += row0[c] > s0
        out.push({ rank: k + 1, b, score: s1, s0, lohi: i1, d: s1 - s0, was })
      }
    }
    return out
  }, [tab, topView, K, N, F, a, i0, i1])

  return (
    <section className="analysis" aria-label="Track rankings">
      <div className="analysis-head">
        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === 'rank'} onClick={() => setTab('rank')}>
            Rank shift
          </button>
          <button type="button" role="tab" aria-selected={tab === 'top'} onClick={() => setTab('top')}>
            Nearest in dataset
          </button>
        </div>

        <div className="anchor-picker" role="group" aria-label="Anchor track slot">
          <span className="anchor-label">Anchor</span>
          {slots.map((_, idx) => (
            <button
              key={idx}
              type="button"
              className="anchor-pill num"
              aria-pressed={idx === r}
              onClick={() => setAnchorSlot(idx)}
            >
              {pad2(idx + 1)}
            </button>
          ))}
        </div>
      </div>

      {/* Compact expandable anchor track summary */}
      <div className={`anchor-banner ${anchorOpen ? 'open' : ''}`}>
        <div className="anchor-banner-top">
          <span className="slot-chip row num">{pad2(r + 1)}</span>
          <PlayButton audio={audio} i={a} C={C} />
          <div className="anchor-body">
            <div className="anchor-meta-row">
              <span className="anchor-tag">Anchor track</span>
              <span className="num">#{a + 1}</span>
              <span className="muted">{genresOf(C[a])}</span>
              <SpotifyLink sp={C[a].sp} />
            </div>
            <p className={anchorOpen ? '' : 'clamp-2'}>{C[a].caption}</p>
            {anchorOpen && renderFacts(a)}
          </div>
          <button
            type="button"
            className="expand-btn"
            aria-expanded={anchorOpen}
            onClick={() => setAnchorOpen(v => !v)}
          >
            {anchorOpen ? 'Less' : 'Details'}
          </button>
        </div>
      </div>

      {tab === 'rank' ? (
        <div className="list-block">
          <div className="list-toolbar">
            <span className="list-desc">
              Comparing {rankRows.length} matrix tracks under <strong>{SHORT[instr] || I[1]}</strong> vs. plain embeddings
            </span>
            <Seg
              compact
              label="Sort rank shift"
              value={rankSort}
              onChange={setRankSort}
              options={[
                ['after', 'Instructed'],
                ['before', 'Plain'],
                ['delta', 'Largest shift'],
              ]}
            />
          </div>

          <ol className="track-list">
            {rankRows.map((row, idx) => {
              const isOpen = expanded.has(`r-${row.b}`)
              const displayRank = rankSort === 'before' ? row.rank0 : rankSort === 'after' ? row.rank1 : idx + 1
              return (
                <li key={row.b} className={`track-row ${isOpen ? 'open' : ''}`}>
                  <div className="row-rank">
                    <span className="rk num">{pad2(displayRank)}</span>
                    {row.move === 0 ? (
                      <span className="mv flat num">—</span>
                    ) : (
                      <span className={`mv ${row.move > 0 ? 'up' : 'down'} num`} title={`Was #${row.rank0} in plain`}>
                        {row.move > 0 ? `▲${row.move}` : `▼${Math.abs(row.move)}`}
                      </span>
                    )}
                  </div>

                  <PlayButton audio={audio} i={row.b} C={C} />

                  <div className="row-content">
                    <div className="row-meta">
                      <span className="num">#{row.b + 1}</span>
                      <span className="muted">{genresOf(C[row.b])}</span>
                      <SpotifyLink sp={C[row.b].sp} />
                    </div>
                    <p className={`row-cap ${isOpen ? '' : 'clamp-2'}`}>{C[row.b].caption}</p>
                    {isOpen && renderFacts(row.b)}
                    <button
                      type="button"
                      className="row-more"
                      aria-expanded={isOpen}
                      onClick={() => toggleExpand(`r-${row.b}`)}
                    >
                      {isOpen ? 'Hide details' : 'Caption & diagnostics'}
                    </button>
                  </div>

                  <div className="row-metrics">
                    <div className="metric-nums num">
                      <span className="muted">
                        {scale === 'pct'
                          ? fmtPct(row.p0)
                          : scale === 'z'
                            ? fmtSigned(row.z0, 1, 'σ')
                            : row.s0.toFixed(2)}
                      </span>
                      <span className="muted" aria-hidden="true">→</span>
                      <strong>
                        {scale === 'pct'
                          ? fmtPct(row.p1)
                          : scale === 'z'
                            ? fmtSigned(row.z1, 1, 'σ')
                            : row.s1.toFixed(3)}
                      </strong>
                    </div>
                    <ShiftTrack v0={row.m0} v1={row.m1} lo={scaleLo} hi={scaleHi} />
                    <span className={`delta ${row.dm >= 0 ? 'up' : 'down'}`}>
                      {scale === 'pct'
                        ? `${row.dm >= 0 ? '+' : '−'}${Math.round(Math.abs(row.dm))} pct`
                        : scale === 'z'
                          ? fmtSigned(row.dm, 2, 'σ')
                          : fmtDelta(row.d)}
                    </span>
                  </div>
                </li>
              )
            })}
          </ol>
        </div>
      ) : (
        <div className="list-block">
          <div className="list-toolbar">
            <span className="list-desc">
              Exact top {K} nearest tracks from all {N.toLocaleString()} captions
            </span>
            <Seg
              compact
              label="Nearest neighbors view"
              value={topView}
              onChange={setTopView}
              options={[
                ['before', 'Plain'],
                ['after', 'Instructed'],
              ]}
            />
          </div>

          <ol className="track-list">
            {topRows.map(row => {
              const isOpen = expanded.has(`t-${topView}-${row.b}`)
              const pct = Math.max(2, Math.min(100, ((row.score - row.lohi.lo) / (row.lohi.hi - row.lohi.lo || 1)) * 100))
              return (
                <li key={row.b} className={`track-row ${isOpen ? 'open' : ''}`}>
                  <div className="row-rank">
                    <span className="rk num">{pad2(row.rank)}</span>
                    {row.was !== null &&
                      (row.was === row.rank ? (
                        <span className="mv flat num">—</span>
                      ) : (
                        <span className={`mv ${row.was > row.rank ? 'up' : 'down'} num`} title={`Plain rank #${row.was}`}>
                          {row.was > row.rank ? '▲' : '▼'}#{row.was}
                        </span>
                      ))}
                  </div>

                  <PlayButton audio={audio} i={row.b} C={C} />

                  <div className="row-content">
                    <div className="row-meta">
                      <span className="num">#{row.b + 1}</span>
                      <span className="muted">{genresOf(C[row.b])}</span>
                      <SpotifyLink sp={C[row.b].sp} />
                    </div>
                    <p className={`row-cap ${isOpen ? '' : 'clamp-2'}`}>{C[row.b].caption}</p>
                    {isOpen && renderFacts(row.b)}
                    <button
                      type="button"
                      className="row-more"
                      aria-expanded={isOpen}
                      onClick={() => toggleExpand(`t-${topView}-${row.b}`)}
                    >
                      {isOpen ? 'Hide details' : 'Caption & diagnostics'}
                    </button>
                  </div>

                  <div className="row-metrics">
                    <div className="metric-nums num">
                      <strong>
                        {scale === 'pct' && d0 && d1
                          ? fmtPct(pctOf(topView === 'before' ? d0 : d1, row.score))
                          : scale === 'z' && d0 && d1
                            ? fmtSigned(zOf(topView === 'before' ? d0 : d1, row.score), 2, 'σ')
                            : row.score.toFixed(3)}
                      </strong>
                    </div>
                    <span className="bar">
                      <i style={{ width: `${pct}%` }} />
                    </span>
                    {row.d !== null && (
                      <span
                        className={`delta ${
                          (scale === 'pct' && d0 && d1
                            ? pctOf(d1, row.score) - pctOf(d0, row.s0)
                            : scale === 'z' && d0 && d1
                              ? zOf(d1, row.score) - zOf(d0, row.s0)
                              : row.d) >= 0
                            ? 'up'
                            : 'down'
                        }`}
                      >
                        {scale === 'pct' && d0 && d1
                          ? (() => {
                              const dp = pctOf(d1, row.score) - pctOf(d0, row.s0)
                              return `${dp >= 0 ? '+' : '−'}${Math.round(Math.abs(dp))} pct`
                            })()
                          : scale === 'z' && d0 && d1
                            ? fmtSigned(zOf(d1, row.score) - zOf(d0, row.s0), 2, 'σ')
                            : fmtDelta(row.d)}
                      </span>
                    )}
                  </div>
                </li>
              )
            })}
          </ol>
        </div>
      )}
    </section>
  )
}

/* ---------- About Slide-Over Drawer ---------- */
function AboutDrawer({ M, N, close }) {
  const errs = Object.values(M.files)
    .map(f => f.cell_abs_err)
    .filter(x => x != null)
  const err = errs.reduce((a, b) => a + b, 0) / (errs.length || 1)

  useEffect(() => {
    const onKey = e => e.key === 'Escape' && close()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [close])

  return (
    <div className="modal-scrim drawer-scrim" onMouseDown={e => e.target === e.currentTarget && close()}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-label="Methodology and notes">
        <div className="drawer-head">
          <h2>About this probe</h2>
          <button type="button" className="icon-btn" aria-label="Close methodology panel" onClick={close}>
            <CloseIcon />
          </button>
        </div>
        <div className="drawer-body">
          <div className="about-item">
            <h3>Data</h3>
            <p>
              {N.toLocaleString()} Music4All tracks with ACE-Step captions, at most 30 tracks per first genre. Every
              teacher embeds each caption together with the instruction and compares captions under the same instruction.
            </p>
          </div>
          <div className="about-item">
            <h3>Teachers</h3>
            <p>
              Qwen3-Embedding-8B with the instruction worded as a question; InBedder Llama-2-7B, whose embedding is the
              hidden state that would produce the answer; the same InBedder told it may answer “none”; and an LLM
              extraction teacher, where Qwen3.5-9B writes the answer and Qwen3-Embedding-8B embeds it.
            </p>
          </div>
          <div className="about-item">
            <h3>Not applicable</h3>
            <p>
              JEV-9B gives a calibrated probability that the caption answers the question. Embedder confidence is a
              caption’s similarity to the null caption “A piece of music.” under the same instruction. AUROC in the N/A
              panel measures how well that confidence finds the captions JEV or the LLM call unanswerable.
            </p>
          </div>
          <div className="about-item">
            <h3>Precision</h3>
            <p>
              Matrix cells and the selected-caption ranking use {M.dim}-dimension compressed embeddings (mean absolute
              error {err.toFixed(4)} in cosine). The top 10 lists, their scores, and the colour ranges are exact; the
              change and old rank in the top 10 use the compressed no-instruction embeddings.
            </p>
          </div>
          <div className="about-item">
            <h3>Audio</h3>
            <p>
              The 30-second Music4All previews the captions describe stream from the project’s audio Space; this site
              stores no audio. Spotify links open the full track.
            </p>
          </div>
          <div className="about-item">
            <h3>Shortcuts</h3>
            <dl className="shortcuts">
              <div>
                <dt>Step instructions</dt>
                <dd>
                  <kbd>[</kbd> <kbd>]</kbd>
                </dd>
              </div>
              <div>
                <dt>Search instructions</dt>
                <dd>
                  <kbd>/</kbd> or <kbd>⌘K</kbd>
                </dd>
              </div>
              <div>
                <dt>Navigate matrix</dt>
                <dd>
                  <kbd>↑</kbd> <kbd>↓</kbd> <kbd>←</kbd> <kbd>→</kbd>
                </dd>
              </div>
              <div>
                <dt>Play / pause audio</dt>
                <dd>
                  <kbd>Space</kbd>
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </aside>
    </div>
  )
}

/* ---------- Docked Studio Audio Deck ---------- */
function NowPlaying({ audio, C, theme }) {
  const i = audio.idx
  const c = C[i]
  const dur = audio.dur || 30
  const frac = Math.max(0, Math.min(1, audio.t / dur))

  return (
    <div className="deck" role="region" aria-label="Now playing">
      <div className="deck-inner">
        <button
          type="button"
          className="deck-play"
          aria-label={audio.playing ? 'Pause audio' : 'Play audio'}
          onClick={() => audio.toggle(i, c.id)}
        >
          {audio.loading ? <span className="spin" aria-hidden="true" /> : audio.playing ? <PauseIcon /> : <PlayIcon />}
        </button>

        <div className="deck-info">
          <div className="deck-top">
            <span className="num deck-id">#{i + 1}</span>
            <span className="deck-genres">{genresOf(c)}</span>
            <SpotifyLink sp={c.sp} />
          </div>
          <div className="deck-cap">{audio.error ? 'Could not load this audio preview.' : c.caption}</div>
        </div>

        <div className="deck-scrub">
          <span className="num deck-time">{fmtT(audio.t)}</span>
          <input
            type="range"
            className="scrub-input"
            min={0}
            max={1000}
            value={Math.round(frac * 1000)}
            aria-label="Seek audio position"
            style={{ '--p': `${frac * 100}%` }}
            onChange={e => audio.seek(Number(e.target.value) / 1000)}
          />
          <span className="num deck-time">{fmtT(dur)}</span>
        </div>

        {LIVE_WAVE && <Wave audio={audio} theme={theme} />}

        <button type="button" className="icon-btn" aria-label="Stop audio" onClick={audio.stop}>
          <CloseIcon />
        </button>
      </div>
    </div>
  )
}
