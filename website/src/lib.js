// Data access for the probe export (probe_teachers.py export), URL state, and audio streaming.
// Data files live in public/data; audio streams from the Music Lenses Hugging Face Space (no audio bytes in this repo).

export const DATA = `${import.meta.env.BASE_URL}data/`
export const AUDIO = id => `https://pliploop-music-lenses-audio-stream.hf.space/audio/${id}.mp3`

export const MODELS = {
  qwen3emb8b_q: ['Qwen3-Emb 8B', 'Question wording'],
  inbedder7b: ['InBedder 7B', 'Answer-is-embedding'],
  inbedder7b_na: ['InBedder 7B · none', 'May answer “none”'],
  llm_extract: ['LLM extraction', 'Qwen3.5-9B → Qwen3-Emb'],
}

export const NA_MODES = [
  ['off', 'Off', 'Show every pair'],
  ['jev', 'JEV-9B', 'Calibrated P(answerable) below 0.5'],
  ['anchor', 'Embedder confidence', 'Too close to the null caption “A piece of music.”'],
  ['none', 'InBedder says “none”', 'Literal answer of InBedder 7B · none'],
  ['llm', 'LLM says “not mentioned”', 'Qwen3.5-9B extraction answer'],
]

export const KIND = {
  attribute: 'Attribute',
  question: 'Yes / no question',
  paraphrase: 'Paraphrase',
}
export const kindOf = k => KIND[k.split(':')[0]] || k

// Qwen3.5-9B often paraphrases the requested "not mentioned"
export const NOT_MENTIONED =
  /^not mentioned|\b(does not|doesn't|do not) (state|specify|mention|imply|indicate|say)|\bnot (specified|stated|mentioned|indicated)/i

// InBedder is trained for ~3-token answers; greedy decoding past that loops, so cut at the first repeated 3-word phrase
export function trimLoop(t) {
  const w = t.split(/\s+/)
  const seen = new Set()
  for (let i = 0; i + 2 < w.length; i++) {
    const g = w.slice(i, i + 3).join(' ').toLowerCase()
    if (seen.has(g)) return w.slice(0, i).join(' ') + '…'
    seen.add(g)
  }
  return t
}

function b64(t) {
  const s = atob(t.trim())
  const u = new Uint8Array(s.length)
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i)
  return u.buffer
}

const jsonCache = {}
export async function getJson(path) {
  if (!(path in jsonCache)) {
    jsonCache[path] = fetch(DATA + path)
      .then(r => (r.ok ? r.json() : null))
      .catch(() => null)
  }
  return jsonCache[path]
}

export async function getJev(meta) {
  if (!meta.jev_order) return null
  try {
    return new Uint8Array(b64(await (await fetch(DATA + 'bin/jev.txt')).text()))
  } catch {
    return null
  }
}

// One (teacher, instruction) file: int8 compressed embeddings, exact top-K neighbours, null-caption similarity
const fileCache = {}
export function getFile(meta, model, iid) {
  const key = `${model}/${iid}`
  if (!fileCache[key]) {
    fileCache[key] = fetch(`${DATA}bin/${model}__${iid}.txt`)
      .then(r => r.text())
      .then(t => {
        const buf = b64(t)
        const info = meta.files[key]
        const { n: N, k: K, dim: D } = meta
        let o = 0
        const take = (T, len, bytes) => {
          const a = new T(buf, o, len)
          o += len * bytes
          return a
        }
        const f = {
          info,
          emb: take(Int8Array, N * D, 1),
          idx: take(Uint16Array, N * K, 2),
          sim: take(Uint16Array, N * K, 2),
        }
        if (iid !== 'none' && info.app) f.app = take(Uint16Array, N, 2)
        f.sc2 = Float32Array.from(info.scale, s => s * s)
        return f
      })
  }
  return fileCache[key]
}

export const deq = (q, lo, hi) => lo + ((hi - lo) * q) / 65535

export function cell(f, dim, a, b) {
  let s = 0
  const e = f.emb
  const oa = a * dim
  const ob = b * dim
  for (let k = 0; k < dim; k++) s += e[oa + k] * e[ob + k] * f.sc2[k]
  return s
}

export function search(C, q) {
  const toks = q.toLowerCase().split(/\s+/).filter(Boolean)
  const hits = []
  for (let i = 0; i < C.length && hits.length < 30; i++) {
    const c = C[i]
    const hay = `${c.caption} ${c.genres.join(' ')} #${i + 1}`.toLowerCase()
    if (toks.every(t => hay.includes(t))) hits.push(i)
  }
  return hits
}

// Perceptually balanced Swiss palette endpoints for sequential & diverging heatmaps
export const PALETTE = {
  light: {
    zero: [247, 247, 245], // archival paper
    high: [214, 40, 40], // Swiss vermilion
    gain: [14, 124, 107], // deep pine-teal
    loss: [214, 40, 40], // Swiss vermilion
    inkLight: '#ffffff',
    inkDark: '#111214',
  },
  dark: {
    zero: [26, 28, 32], // elevated obsidian
    high: [224, 62, 54], // luminous vermilion
    gain: [22, 160, 133], // studio teal
    loss: [224, 62, 54], // luminous vermilion
    inkLight: '#f4f4f2',
    inkDark: '#0f1012',
  },
}

export const mix = (a, b, t) => a.map((x, k) => Math.round(x + (b[k] - x) * t))

// WCAG relative luminance to guarantee legible cell numerals on every shade
export function cellInk([r, g, b], theme = 'light') {
  const lin = c => {
    const v = c / 255
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  }
  const L = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
  const p = PALETTE[theme] || PALETTE.light
  return L > 0.34 ? p.inkDark : p.inkLight
}

// URL state helpers (SSR-safe)
export function readUrlState() {
  if (typeof window === 'undefined') return {}
  const sp = new URLSearchParams(window.location.search)
  const slotsRaw = sp.get('s')
  const slots = slotsRaw
    ? slotsRaw
        .split(',')
        .map(x => Number.parseInt(x, 10))
        .filter(x => Number.isInteger(x) && x >= 0)
    : null
  return {
    model: sp.get('m') || null,
    instr: sp.get('i') || null,
    view: ['before', 'after', 'delta'].includes(sp.get('v')) ? sp.get('v') : null,
    na: ['off', 'jev', 'anchor', 'none', 'llm'].includes(sp.get('na')) ? sp.get('na') : null,
    tab: ['rank', 'top'].includes(sp.get('t')) ? sp.get('t') : null,
    slots: slots && slots.length >= 2 ? slots.slice(0, 14) : null,
  }
}

export function writeUrlState({ model, instr, view, na, tab, slots }) {
  if (typeof window === 'undefined' || !model || !instr) return
  const sp = new URLSearchParams()
  sp.set('m', model)
  sp.set('i', instr)
  if (view && view !== 'after') sp.set('v', view)
  if (na && na !== 'off') sp.set('na', na)
  if (tab && tab !== 'rank') sp.set('t', tab)
  if (slots && slots.length) sp.set('s', slots.join(','))
  const next = `${window.location.pathname}?${sp.toString()}${window.location.hash}`
  try {
    window.history.replaceState(null, '', next)
  } catch {
    // ignore in restricted environments
  }
}

// Concise labels used in quick-reference chips and headers
export const SHORT = {
  genre: 'Genre',
  style_para: 'Style',
  instrumentation: 'Instrumentation',
  instr_para: 'Instruments used',
  mood: 'Mood',
  energy: 'Tempo & energy',
  vocal_style: 'Vocal delivery',
  voice: "Singer's voice",
  rhythm: 'Rhythm & groove',
  production: 'Production',
  era: 'Era',
  culture: 'Tradition',
  lead_instr: 'Lead instrument',
  drums: 'Drums',
  bass: 'Bass',
  guitar_tone: 'Guitar tone',
  harmony: 'Harmony',
  use_case: 'Use case',
  intensity: 'Intensity',
  structure: 'Structure',
  q_vocals: 'Instrumental or vocal?',
  q_guitar_solo: 'Guitar solo?',
  q_brass: 'Sax or brass?',
  q_acoustic: 'Acoustic or electronic?',
  q_gender: "Singer's gender?",
  q_dance: 'Danceable?',
  q_synth: 'Synths?',
  q_piano: 'Piano or keys?',
  q_happy: 'Happy or sad?',
  q_language: 'Vocal language?',
}
