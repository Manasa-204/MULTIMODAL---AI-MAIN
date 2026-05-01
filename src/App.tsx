import React, { useState, useRef, useEffect } from 'react';
import {
  Send, FileText, Loader2,
  ChevronRight, GraduationCap, FileUp, ImageIcon, Mic,
  History, MessageSquare, Trash2, Clock, CheckCircle2,
  PanelLeftOpen, PanelLeftClose, Cpu, Sun, Moon,
  Database, X, RefreshCw
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// ── Types ─────────────────────────────────────────────────────────────────────

interface RetrievalResult {
  content: string;
  score: number;
  source: string;
  used?: boolean;
}

interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  intent?: string;
  related?: { name: string; description: string }[];
  sources?: string[];
  contextUsed?: boolean;
  timestamp: Date;
  imagePreview?: string;
  initialResults?: RetrievalResult[];
  rerankedResults?: RetrievalResult[];
}

interface ChatSession {
  id: string;
  messages: ChatMessage[];
  createdAt: Date;
  mode: Mode;
}

interface KBEntry {
  id: string;
  name: string;
  type: 'document' | 'image' | 'audio';
  size: number;
  indexedAt: string;
  chunkCount: number;
  preview: string;
}

type Mode = 'explain' | 'summarize' | 'quiz' | 'analyze';

// ── Constants ─────────────────────────────────────────────────────────────────

const MODES: {
  id: Mode; label: string; emoji: string;
  note: string; placeholder: string;
  light: string; dark: string; btn: string;
}[] = [
  {
    id: 'explain', label: 'Explain', emoji: '✨',
    note: 'Get a clear, structured explanation from first principles to advanced detail.',
    placeholder: 'e.g. Explain how a PID controller works...',
    light: 'bg-violet-50 border-violet-300 text-violet-700',
    dark:  'bg-violet-900/30 border-violet-600 text-violet-300',
    btn:   'bg-violet-500 hover:bg-violet-400',
  },
  {
    id: 'summarize', label: 'Summarize', emoji: '📖',
    note: 'Condense long topics or uploaded documents into concise, reviewable notes.',
    placeholder: 'e.g. Summarize Fourier transforms...',
    light: 'bg-sky-50 border-sky-300 text-sky-700',
    dark:  'bg-sky-900/30 border-sky-600 text-sky-300',
    btn:   'bg-sky-500 hover:bg-sky-400',
  },
  {
    id: 'quiz', label: 'Quiz Me', emoji: '🎯',
    note: 'Generate MCQs and practice questions to test your understanding.',
    placeholder: 'e.g. Quiz me on thermodynamic cycles...',
    light: 'bg-amber-50 border-amber-300 text-amber-700',
    dark:  'bg-amber-900/30 border-amber-600 text-amber-300',
    btn:   'bg-amber-500 hover:bg-amber-400',
  },
  {
    id: 'analyze', label: 'Analyze', emoji: '🔬',
    note: 'Deep-dive into uploaded documents, diagrams, or notes with RAG retrieval.',
    placeholder: 'e.g. What does my uploaded circuit diagram show?',
    light: 'bg-emerald-50 border-emerald-300 text-emerald-700',
    dark:  'bg-emerald-900/30 border-emerald-600 text-emerald-300',
    btn:   'bg-emerald-500 hover:bg-emerald-400',
  },
];

const UPLOAD_TYPES = [
  { label: 'Document', accept: '.pdf,.doc,.docx,.txt', icon: <FileUp size={14} />,   hint: 'PDF, DOC, TXT' },
  { label: 'Image',    accept: 'image/*',              icon: <ImageIcon size={14} />, hint: 'PNG, JPG, SVG' },
  { label: 'Audio',    accept: 'audio/*',              icon: <Mic size={14} />,       hint: 'MP3, WAV, M4A' },
];

const STARTERS = [
  'Explain Laplace transforms with examples',
  'Summarize the laws of thermodynamics',
  'Quiz me on digital logic gates',
  'Analyze my uploaded circuit diagram',
];

const STORAGE_KEY = 'edumind-sessions-v2';
const THEME_KEY   = 'edumind-theme';

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(d: Date) {
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
function fmtDate(d: Date) {
  const diff = new Date().getDate() - d.getDate();
  if (diff === 0) return 'Today';
  if (diff === 1) return 'Yesterday';
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
}
function sessionTitle(msgs: ChatMessage[]) {
  const f = msgs.find((m) => m.role === 'user');
  if (!f) return 'New conversation';
  return f.content.length > 44 ? f.content.slice(0, 44) + '…' : f.content;
}
function fmtBytes(b: number) {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(1)} MB`;
}
function newSession(mode: Mode): ChatSession {
  return { id: crypto.randomUUID(), messages: [], createdAt: new Date(), mode };
}
function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    return (JSON.parse(raw) as ChatSession[]).map((s) => ({
      ...s,
      createdAt: new Date(s.createdAt),
      messages: s.messages.map((m) => ({ ...m, timestamp: new Date(m.timestamp) })),
    }));
  } catch { return []; }
}
function saveSessions(s: ChatSession[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
}
function typeIcon(t: KBEntry['type']) {
  if (t === 'image') return <ImageIcon size={13} />;
  if (t === 'audio') return <Mic size={13} />;
  return <FileText size={13} />;
}
function typeColor(t: KBEntry['type'], dark: boolean) {
  if (t === 'image') return dark ? 'text-violet-400' : 'text-violet-600';
  if (t === 'audio') return dark ? 'text-amber-400'  : 'text-amber-600';
  return dark ? 'text-sky-400' : 'text-sky-600';
}

// ── Retrieval Ranking Panel ───────────────────────────────────────────────────

function AnimatedBar({ score, color, delay = 0 }: { score: number; color: string; delay?: number }) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setWidth(Math.round(score * 100)), delay);
    return () => clearTimeout(t);
  }, [score, delay]);
  return (
    <div className="flex items-center gap-2 w-full">
      <div className="flex-1 h-2 rounded-full bg-slate-200/30 overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-700 ease-out ${color}`}
          style={{ width: `${width}%` }}
        />
      </div>
      <span className="text-[10px] font-mono w-9 text-right shrink-0 tabular-nums">{score.toFixed(3)}</span>
    </div>
  );
}

function RankBadge({ rank, dark }: { rank: number; dark: boolean }) {
  const colors = [
    'bg-amber-400 text-amber-900',
    'bg-slate-400 text-slate-900',
    'bg-orange-600 text-orange-100',
  ];
  const base = rank <= 3 ? colors[rank - 1] : (dark ? 'bg-slate-700 text-slate-300' : 'bg-slate-200 text-slate-600');
  return (
    <span className={`inline-flex items-center justify-center w-5 h-5 rounded-full text-[10px] font-black shrink-0 ${base}`}>
      {rank}
    </span>
  );
}

function RankChangeArrow({ initial, reranked }: { initial: number; reranked: number }) {
  const diff = initial - reranked; // positive = moved up
  if (diff === 0) return <span className="text-[10px] text-slate-500 w-6 text-center">—</span>;
  if (diff > 0)   return <span className="text-[10px] font-bold text-emerald-500 w-6 text-center">↑{diff}</span>;
  return           <span className="text-[10px] font-bold text-red-400 w-6 text-center">↓{Math.abs(diff)}</span>;
}

function RetrievalDebugPanel({
  initialResults, rerankedResults, dark,
}: {
  initialResults:  RetrievalResult[];
  rerankedResults: RetrievalResult[];
  dark: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [view, setView] = useState<'compare' | 'initial' | 'reranked'>('compare');

  // Map content → initial rank for diff arrows
  const initialRankMap = new Map(initialResults.map((r, i) => [r.content, i + 1]));

  const panelBg  = dark ? 'bg-slate-900/80 border-slate-700' : 'bg-white border-slate-200 shadow-sm';
  const headerBg = dark ? 'bg-slate-800/70 hover:bg-slate-800' : 'bg-slate-50 hover:bg-slate-100';
  const rowBg    = dark ? 'bg-slate-800/50 border-slate-700/60' : 'bg-slate-50 border-slate-200';
  const mutedTxt = dark ? 'text-slate-500' : 'text-slate-400';
  const labelTxt = dark ? 'text-slate-300' : 'text-slate-600';

  const scoreColor = (s: number) =>
    s > 0.7 ? 'bg-emerald-500' : s > 0.45 ? 'bg-amber-400' : 'bg-red-400';
  const scoreText = (s: number) =>
    s > 0.7 ? 'text-emerald-500' : s > 0.45 ? 'text-amber-500' : 'text-red-400';

  return (
    <div className={`mt-2 rounded-2xl border text-[11px] overflow-hidden w-full ${panelBg}`}>

      {/* ── Toggle header ── */}
      <button
        onClick={() => setOpen(v => !v)}
        className={`w-full flex items-center gap-2 px-3 py-2.5 transition-colors ${headerBg}`}
      >
        <span className="text-base">🔍</span>
        <span className={`font-bold text-xs ${labelTxt}`}>Retrieval Ranking</span>
        <span className={`text-[10px] ${mutedTxt}`}>
          {initialResults.length} chunks retrieved
        </span>
        <div className="ml-auto flex items-center gap-2">
          {/* Quick score pills */}
          {rerankedResults.slice(0, 3).map((r, i) => (
            <span key={i} className={`hidden sm:inline font-mono text-[10px] font-bold ${scoreText(r.score)}`}>
              {r.score.toFixed(2)}
            </span>
          ))}
          <ChevronRight size={14} className={`${mutedTxt} transition-transform duration-200 ${open ? 'rotate-90' : ''}`} />
        </div>
      </button>

      {/* ── Expanded body ── */}
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="px-3 pb-4 pt-2">

              {/* View switcher */}
              <div className={`flex gap-1 rounded-xl p-1 mb-3 ${dark ? 'bg-slate-800' : 'bg-slate-100'}`}>
                {([
                  { id: 'compare',  label: '⇄ Compare' },
                  { id: 'reranked', label: '⬆ Reranked' },
                  { id: 'initial',  label: '📊 Cosine' },
                ] as const).map(({ id, label }) => (
                  <button key={id} onClick={() => setView(id)}
                    className={`flex-1 rounded-lg py-1.5 text-[10px] font-bold transition-all ${
                      view === id
                        ? (dark ? 'bg-violet-600 text-white shadow' : 'bg-violet-500 text-white shadow')
                        : `${mutedTxt} hover:${labelTxt}`
                    }`}>
                    {label}
                  </button>
                ))}
              </div>

              {/* ── COMPARE VIEW ── side-by-side */}
              {view === 'compare' && (
                <div>
                  <div className="grid grid-cols-2 gap-2 mb-2">
                    <div className={`text-[9px] font-bold uppercase tracking-widest text-center ${mutedTxt}`}>
                      📊 Initial (cosine only)
                    </div>
                    <div className={`text-[9px] font-bold uppercase tracking-widest text-center ${mutedTxt}`}>
                      ⬆ Reranked (cosine + keywords)
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {/* Initial column */}
                    <div className="space-y-1.5">
                      {initialResults.map((r, i) => (
                        <div key={i} className={`rounded-xl border p-2 ${rowBg}`}>
                          <div className="flex items-center gap-1.5 mb-1">
                            <RankBadge rank={i + 1} dark={dark} />
                            <span className={`truncate text-[10px] flex-1 ${mutedTxt}`}>{r.source}</span>
                          </div>
                          <AnimatedBar score={r.score} color={scoreColor(r.score)} delay={i * 80} />
                        </div>
                      ))}
                    </div>
                    {/* Reranked column */}
                    <div className="space-y-1.5">
                      {rerankedResults.map((r, i) => {
                        const wasRank = initialRankMap.get(r.content) ?? i + 1;
                        return (
                          <div key={i} className={`rounded-xl border p-2 ${
                            r.used
                              ? (dark ? 'border-emerald-600 bg-emerald-900/20' : 'border-emerald-400 bg-emerald-50')
                              : wasRank !== i + 1
                                ? (dark ? `${rowBg} border-violet-700/60` : `${rowBg} border-violet-300`)
                                : rowBg
                          }`}>
                            <div className="flex items-center gap-1.5 mb-1">
                              <RankBadge rank={i + 1} dark={dark} />
                              <span className={`truncate text-[10px] flex-1 ${mutedTxt}`}>{r.source}</span>
                              <RankChangeArrow initial={wasRank} reranked={i + 1} />
                            </div>
                            <AnimatedBar score={r.score} color={scoreColor(r.score)} delay={i * 80 + 40} />
                            {r.used && (
                              <span className="mt-1.5 inline-flex items-center gap-1 rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2 py-0.5 text-[9px] font-bold text-emerald-500">
                                ✦ Used in Answer
                              </span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                  {/* Legend */}
                  <div className={`mt-3 flex flex-wrap gap-3 text-[9px] ${mutedTxt} border-t ${dark ? 'border-slate-700' : 'border-slate-200'} pt-2`}>
                    <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-emerald-500 inline-block" /> &gt;0.7 strong</span>
                    <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-400 inline-block" /> 0.45–0.7 moderate</span>
                    <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-red-400 inline-block" /> &lt;0.45 weak</span>
                    <span className="flex items-center gap-1 ml-auto"><span className="text-emerald-500 font-bold">↑</span> moved up · <span className="text-red-400 font-bold">↓</span> moved down</span>
                  </div>
                </div>
              )}

              {/* ── SINGLE LIST VIEW (reranked or initial) ── */}
              {(view === 'reranked' || view === 'initial') && (() => {
                const rows = view === 'reranked' ? rerankedResults : initialResults;
                const formula = view === 'reranked'
                  ? 'Score = cosine × 0.7 + keyword overlap × 0.3'
                  : 'Score = raw cosine similarity';
                return (
                  <div>
                    <p className={`text-[9px] ${mutedTxt} mb-2 italic`}>{formula}</p>
                    <div className="space-y-2">
                      {rows.map((r, i) => {
                        const wasRank = view === 'reranked' ? (initialRankMap.get(r.content) ?? i + 1) : i + 1;
                        return (
                          <div key={i} className={`rounded-xl border p-3 ${
                            view === 'reranked' && r.used
                              ? (dark ? 'border-emerald-600 bg-emerald-900/20' : 'border-emerald-400 bg-emerald-50')
                              : rowBg
                          }`}>
                            <div className="flex items-center gap-2 mb-2">
                              <RankBadge rank={i + 1} dark={dark} />
                              {view === 'reranked' && (
                                <RankChangeArrow initial={wasRank} reranked={i + 1} />
                              )}
                              <span className={`font-semibold truncate flex-1 ${labelTxt}`}>{r.source}</span>
                              {view === 'reranked' && r.used && (
                                <span className="shrink-0 inline-flex items-center gap-1 rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2 py-0.5 text-[9px] font-bold text-emerald-500">
                                  ✦ Used in Answer
                                </span>
                              )}
                              <span className={`font-mono font-bold text-xs shrink-0 ${scoreText(r.score)}`}>
                                {r.score.toFixed(3)}
                              </span>
                            </div>
                            <AnimatedBar score={r.score} color={scoreColor(r.score)} delay={i * 100} />
                            <p className={`mt-2 leading-relaxed line-clamp-2 ${mutedTxt}`}>
                              {r.content.slice(0, 140)}…
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}

            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

// ── Main Component ────────────────────────────────────────────────────────────
export default function App() {
  const [dark, setDark]               = useState(() => localStorage.getItem(THEME_KEY) !== 'light');
  const [sessions, setSessions]       = useState<ChatSession[]>(() => loadSessions());
  const [activeId, setActiveId]       = useState<string>(() => { const s = loadSessions(); return s.length > 0 ? s[0].id : newSession('explain').id; });
  const [mode, setMode]               = useState<Mode>('explain');
  const [panel, setPanel]             = useState<'chat' | 'kb'>('chat');
  const [query, setQuery]             = useState('');
  const [loading, setLoading]         = useState(false);
  const [uploading, setUploading]     = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [toast, setToast]             = useState<string | null>(null);
  const [kbEntries, setKbEntries]     = useState<KBEntry[]>([]);
  const [kbLoading, setKbLoading]     = useState(false);
  const [lightboxImg, setLightboxImg] = useState<string | null>(null);

  const fileRefs  = useRef<Record<string, HTMLInputElement | null>>({});
  const chatEnd   = useRef<HTMLDivElement>(null);
  const textarea  = useRef<HTMLTextAreaElement>(null);

  const d = dark;

  useEffect(() => { localStorage.setItem(THEME_KEY, d ? 'dark' : 'light'); }, [d]);
  useEffect(() => { if (sessions.length === 0) { const s = newSession(mode); setSessions([s]); setActiveId(s.id); } }, []);
  useEffect(() => { saveSessions(sessions); }, [sessions]);
  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: 'smooth' }); }, [sessions, activeId, loading]);

  const activeSession = sessions.find((s) => s.id === activeId) ?? sessions[0];
  const messages      = activeSession?.messages ?? [];
  const currentMode   = MODES.find((m) => m.id === mode)!;

  function showToast(msg: string) { setToast(msg); setTimeout(() => setToast(null), 3000); }

  function updateSession(id: string, fn: (s: ChatSession) => ChatSession) {
    setSessions((prev) => prev.map((s) => s.id === id ? fn(s) : s));
  }
  function startNewChat() {
    const s = newSession(mode);
    setSessions((prev) => [s, ...prev]);
    setActiveId(s.id);
    setQuery('');
  }
  function deleteSession(id: string) {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (activeId === id) setActiveId(next[0]?.id ?? newSession(mode).id);
      if (next.length === 0) { const s = newSession(mode); return [s]; }
      return next;
    });
  }

  async function loadKB() {
    setKbLoading(true);
    try { const r = await fetch('/api/kb'); const d = await r.json(); setKbEntries(d.entries ?? []); }
    catch { /* ignore */ } finally { setKbLoading(false); }
  }
  useEffect(() => { if (panel === 'kb') loadKB(); }, [panel]);

  async function deleteKBEntry(id: string) {
    await fetch(`/api/kb/${id}`, { method: 'DELETE' });
    setKbEntries((prev) => prev.filter((e) => e.id !== id));
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>, typeLabel: string) {
    if (!e.target.files?.length) return;
    setUploading(typeLabel);
    const fd = new FormData();
    Array.from(e.target.files).forEach((f: File) => fd.append('files', f));
    try {
      const res  = await fetch('/api/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (res.ok) {
        const n = e.target.files!.length;
        const names = Array.from(e.target.files!).map((f: File) => f.name).join(', ');
        const msg: ChatMessage = {
          role: 'assistant',
          content: `✅ Indexed ${n} ${typeLabel.toLowerCase()} file${n > 1 ? 's' : ''} into the knowledge base.\n📎 ${names}\n\nSwitch to Analyze mode and ask questions about them!`,
          timestamp: new Date(),
        };
        updateSession(activeId, (s) => ({ ...s, messages: [...s.messages, msg] }));
        showToast(`${n} ${typeLabel} file${n > 1 ? 's' : ''} indexed ✓`);
        if (panel === 'kb') loadKB();
      } else { alert(data.error); }
    } catch (err) { console.error(err); }
    finally { setUploading(null); if (fileRefs.current[typeLabel]) fileRefs.current[typeLabel]!.value = ''; }
  }

  async function handleQuery() {
    if (!query.trim() || loading) return;
    const q = query;
    setQuery('');
    if (textarea.current) { textarea.current.style.height = 'auto'; }
    const modePrefix: Record<Mode, string> = {
      explain: q, summarize: `Summarize: ${q}`, quiz: `Generate a quiz about: ${q}`, analyze: q,
    };
    const userMsg: ChatMessage = { role: 'user', content: q, timestamp: new Date() };
    updateSession(activeId, (s) => ({ ...s, mode, messages: [...s.messages, userMsg] }));
    setLoading(true);
    try {
      const res  = await fetch('/api/query', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: modePrefix[mode] }) });
      const data = await res.json();
      const aMsg: ChatMessage = {
        role: 'assistant', content: data.answer ?? data.error ?? 'Something went wrong.',
        intent: data.intent, related: data.related, sources: data.sources, contextUsed: data.contextUsed,
        initialResults: data.initialResults ?? [],
        rerankedResults: data.rerankedResults ?? [],
        timestamp: new Date(),
      };
      updateSession(activeId, (s) => ({ ...s, messages: [...s.messages, aMsg] }));
    } catch (err) { console.error(err); }
    finally { setLoading(false); }
  }

  function onKey(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleQuery(); }
  }
  function onTextChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setQuery(e.target.value);
    e.target.style.height = 'auto';
    e.target.style.height = Math.min(e.target.scrollHeight, 160) + 'px';
  }

  // ── Theme classes ──────────────────────────────────────────────────────────
  const bg      = d ? 'bg-slate-950'  : 'bg-orange-50';
  const surface = d ? 'bg-slate-900'  : 'bg-white';
  const border  = d ? 'border-slate-800' : 'border-orange-200';
  const txt     = d ? 'text-slate-100' : 'text-slate-800';
  const sub     = d ? 'text-slate-400' : 'text-slate-500';
  const muted   = d ? 'text-slate-600' : 'text-slate-400';
  const hover   = d ? 'hover:bg-slate-800' : 'hover:bg-orange-100';
  const inputBg = d ? 'bg-slate-800'   : 'bg-white';
  const msgUser = d ? 'bg-violet-600 text-white' : 'bg-violet-500 text-white';
  const msgBot  = d ? 'bg-slate-800 border border-slate-700 text-slate-200' : 'bg-white border border-orange-200 text-slate-700 shadow-sm';
  const chip    = d ? 'border-slate-700 bg-slate-800 text-slate-400 hover:border-violet-500 hover:text-violet-400' : 'border-orange-200 bg-orange-50 text-orange-600 hover:border-violet-400 hover:text-violet-600';

  return (
    <div className={`flex h-screen ${bg} ${txt} overflow-hidden font-sans transition-colors duration-200`}>

      {/* Lightbox */}
      <AnimatePresence>
        {lightboxImg && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4"
            onClick={() => setLightboxImg(null)}>
            <img src={lightboxImg} className="max-w-full max-h-full rounded-xl shadow-2xl" alt="preview" />
            <button className="absolute top-4 right-4 text-white/70 hover:text-white"><X size={24} /></button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Sidebar ── */}
      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <motion.aside initial={{ width: 0, opacity: 0 }} animate={{ width: 272, opacity: 1 }} exit={{ width: 0, opacity: 0 }} transition={{ duration: 0.18 }}
            className={`flex flex-col border-r ${border} ${surface} overflow-hidden shrink-0`}>

            {/* Logo */}
            <div className={`flex items-center gap-3 px-4 py-4 border-b ${border}`}>
              <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-violet-500 to-pink-500 flex items-center justify-center shadow-lg">
                <GraduationCap size={18} className="text-white" />
              </div>
              <div>
                <p className="text-sm font-bold">EduMind</p>
                <p className={`text-[10px] uppercase tracking-widest ${muted}`}>Engineering Tutor</p>
              </div>
              <button onClick={() => setDark((v) => !v)} className={`ml-auto p-1.5 rounded-lg ${hover} ${sub} transition-colors`}>
                {d ? <Sun size={15} /> : <Moon size={15} />}
              </button>
            </div>

            {/* Nav */}
            <div className={`flex gap-1 px-3 pt-3 pb-2 border-b ${border}`}>
              {(['chat', 'kb'] as const).map((p) => (
                <button key={p} onClick={() => setPanel(p)}
                  className={`flex-1 flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-semibold transition-colors ${
                    panel === p ? 'bg-violet-500 text-white' : `${hover} ${sub}`}`}>
                  {p === 'chat' ? <MessageSquare size={13} /> : <Database size={13} />}
                  {p === 'chat' ? 'Chats' : 'Knowledge Base'}
                </button>
              ))}
            </div>

            {panel === 'chat' ? (
              <>
                <div className="px-3 pt-2">
                  <button onClick={startNewChat}
                    className={`w-full flex items-center gap-2 rounded-lg border ${border} px-3 py-2 text-xs ${sub} ${hover} transition-colors`}>
                    <MessageSquare size={13} /> New conversation
                  </button>
                </div>
                <div className="flex-1 overflow-y-auto px-3 py-2 space-y-0.5">
                  <p className={`px-1 py-1 text-[10px] font-semibold uppercase tracking-widest ${muted} flex items-center gap-1`}>
                    <History size={10} /> Recent
                  </p>
                  {sessions.map((s) => (
                    <div key={s.id} onClick={() => setActiveId(s.id)}
                      className={`group flex items-start gap-2 rounded-lg px-3 py-2 cursor-pointer transition-colors ${
                        s.id === activeId ? (d ? 'bg-slate-800' : 'bg-violet-50 border border-violet-200') : hover}`}>
                      <MessageSquare size={12} className={`mt-0.5 shrink-0 ${muted}`} />
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium truncate">{sessionTitle(s.messages)}</p>
                        <p className={`text-[10px] ${muted} flex items-center gap-1 mt-0.5`}>
                          <Clock size={9} />{fmtDate(s.createdAt)}
                          <span className="capitalize opacity-70">· {s.mode}</span>
                        </p>
                      </div>
                      <button onClick={(e) => { e.stopPropagation(); deleteSession(s.id); }}
                        className={`opacity-0 group-hover:opacity-100 p-0.5 rounded hover:text-red-400 ${sub} transition-all`}>
                        <Trash2 size={11} />
                      </button>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="flex-1 overflow-y-auto px-3 py-2">
                <div className="flex items-center justify-between mb-2">
                  <p className={`text-[10px] font-semibold uppercase tracking-widest ${muted}`}>Indexed files</p>
                  <button onClick={loadKB} className={`p-1 rounded ${hover} ${sub} transition-colors`}>
                    <RefreshCw size={11} className={kbLoading ? 'animate-spin' : ''} />
                  </button>
                </div>
                {kbEntries.length === 0 ? (
                  <div className={`text-center py-8 ${muted} text-xs`}>
                    <Database size={24} className="mx-auto mb-2 opacity-30" />
                    No files indexed yet.<br />Upload documents, images, or audio below.
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {kbEntries.map((e) => (
                      <div key={e.id} className={`rounded-xl border ${border} ${d ? 'bg-slate-800/50' : 'bg-orange-50'} p-3`}>
                        <div className="flex items-start gap-2">
                          <span className={typeColor(e.type, d)}>{typeIcon(e.type)}</span>
                          <div className="min-w-0 flex-1">
                            <p className="text-xs font-semibold truncate">{e.name}</p>
                            <p className={`text-[10px] ${muted} mt-0.5`}>
                              {fmtBytes(e.size)} · {e.chunkCount} chunks · {new Date(e.indexedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                            </p>
                            {e.preview && (
                              <p className={`text-[10px] ${muted} mt-1 line-clamp-2 leading-relaxed`}>{e.preview}</p>
                            )}
                          </div>
                          <button onClick={() => deleteKBEntry(e.id)} className={`shrink-0 p-0.5 rounded hover:text-red-400 ${sub} transition-colors`}>
                            <Trash2 size={11} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className={`px-4 py-2.5 border-t ${border}`}>
              <p className={`text-[10px] ${muted}`}>Ollama · LangGraph · RAG · Local</p>
            </div>
          </motion.aside>
        )}
      </AnimatePresence>

      {/* ── Main ── */}
      <div className="flex flex-col flex-1 min-w-0">

        {/* Header */}
        <header className={`flex items-center gap-3 px-4 py-3 border-b ${border} ${surface} shrink-0`}>
          <button onClick={() => setSidebarOpen((v) => !v)} className={`p-1.5 rounded-lg ${sub} ${hover} transition-colors`}>
            {sidebarOpen ? <PanelLeftClose size={17} /> : <PanelLeftOpen size={17} />}
          </button>
          <GraduationCap size={17} className="text-violet-500" />
          <span className="text-sm font-semibold truncate">
            {sessionTitle(messages) === 'New conversation' ? 'Engineering Tutor' : sessionTitle(messages)}
          </span>
          <div className="ml-auto flex items-center gap-2">
            <AnimatePresence>
              {toast && (
                <motion.div initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                  className="flex items-center gap-1.5 rounded-full bg-emerald-500/20 border border-emerald-500/40 px-3 py-1 text-xs text-emerald-500">
                  <CheckCircle2 size={11} />{toast}
                </motion.div>
              )}
            </AnimatePresence>
            <button onClick={() => setDark((v) => !v)} className={`p-1.5 rounded-lg ${sub} ${hover} transition-colors`}>
              {d ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        </header>

        {/* Mode selector */}
        <div className={`shrink-0 px-4 pt-3 pb-2 border-b ${border} ${surface}`}>
          <div className="grid grid-cols-4 gap-2 max-w-2xl mx-auto">
            {MODES.map((m) => (
              <button key={m.id} onClick={() => setMode(m.id)}
                className={`flex flex-col items-center gap-1 rounded-xl border px-2 py-2.5 text-center transition-all ${
                  mode === m.id ? (d ? m.dark : m.light) : `${d ? 'border-slate-800 bg-slate-900/50 text-slate-500 hover:border-slate-700' : `border-orange-200 bg-orange-50/50 ${sub} hover:border-orange-300`}`}`}>
                <span className="text-base leading-none">{m.emoji}</span>
                <span className="text-[11px] font-bold">{m.label}</span>
              </button>
            ))}
          </div>
          <motion.p key={mode} initial={{ opacity: 0, y: 3 }} animate={{ opacity: 1, y: 0 }}
            className={`mt-1.5 text-center text-[11px] ${muted} max-w-2xl mx-auto`}>
            {currentMode.note}
          </motion.p>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-4 py-4">
          <div className="max-w-2xl mx-auto space-y-4">
            <AnimatePresence initial={false}>
              {messages.length === 0 && (
                <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
                  className="flex flex-col items-center justify-center py-12 text-center">
                  <div className={`w-16 h-16 rounded-2xl bg-gradient-to-br from-violet-500 to-pink-500 flex items-center justify-center mb-4 shadow-lg shadow-violet-500/20`}>
                    <GraduationCap size={30} className="text-white" />
                  </div>
                  <h2 className="text-lg font-bold mb-1">Ask anything engineering</h2>
                  <p className={`text-sm ${sub} max-w-xs`}>Circuits, thermodynamics, algorithms, mechanics — upload your notes or just ask.</p>
                  <div className="mt-5 grid grid-cols-1 sm:grid-cols-2 gap-2 w-full max-w-lg">
                    {STARTERS.map((p, i) => (
                      <button key={i} onClick={() => setQuery(p)}
                        className={`text-left rounded-xl border ${border} ${d ? 'bg-slate-900 hover:bg-slate-800' : 'bg-white hover:bg-orange-50'} px-4 py-3 text-xs ${sub} hover:${txt} transition-all`}>
                        {p}
                      </button>
                    ))}
                  </div>
                </motion.div>
              )}

              {messages.map((msg, idx) => (
                <motion.div key={idx} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}
                  className={`flex gap-2.5 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  {msg.role === 'assistant' && (
                    <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-violet-500 to-pink-500 flex items-center justify-center shrink-0 mt-1 shadow">
                      <Cpu size={13} className="text-white" />
                    </div>
                  )}
                  <div className={`max-w-[80%] flex flex-col gap-1 ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
                    {msg.imagePreview && (
                      <img src={msg.imagePreview} alt="uploaded" onClick={() => setLightboxImg(msg.imagePreview!)}
                        className="max-w-[200px] rounded-xl border border-violet-300 cursor-zoom-in mb-1 shadow" />
                    )}
                    <div className={`rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${msg.role === 'user' ? `${msgUser} rounded-tr-sm` : `${msgBot} rounded-tl-sm`}`}>
                      {msg.content}
                    </div>
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="flex flex-wrap gap-1 mt-0.5">
                        {msg.sources.map((src, i) => (
                          <span key={i} className={`flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${d ? 'border-emerald-800 bg-emerald-900/30 text-emerald-400' : 'border-emerald-200 bg-emerald-50 text-emerald-600'}`}>
                            <FileText size={9} />{src}
                          </span>
                        ))}
                      </div>
                    )}
                    {/* ── Retrieval debug panel ── */}
                    {msg.role === 'assistant' && msg.initialResults && msg.initialResults.length > 0 && (
                      <RetrievalDebugPanel
                        initialResults={msg.initialResults}
                        rerankedResults={msg.rerankedResults ?? []}
                        dark={d}
                      />
                    )}
                    {msg.related && msg.related.length > 0 && (
                      <div className="flex flex-wrap gap-2 mt-1">
                        {msg.related.map((c, i) => (
                          <button key={i} onClick={() => setQuery(`Explain ${c.name}`)}
                            className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition-all hover:-translate-y-0.5 ${chip}`}>
                            <span className="flex items-center gap-1 text-[11px] font-semibold">
                              {c.name}<ChevronRight size={9} />
                            </span>
                            {c.description && (
                              <span className={`text-[10px] mt-0.5 leading-snug ${muted}`}>
                                {c.description}
                              </span>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className={`flex items-center gap-2 text-[10px] ${muted}`}>
                      <span>{fmt(msg.timestamp)}</span>
                      {msg.intent && <span className="capitalize">· {msg.intent}</span>}
                      {msg.contextUsed && <span className="text-emerald-500 flex items-center gap-0.5"><CheckCircle2 size={9} />RAG</span>}
                    </div>
                  </div>
                  {msg.role === 'user' && (
                    <div className={`w-7 h-7 rounded-lg ${d ? 'bg-slate-800 border-slate-700' : 'bg-orange-100 border-orange-200'} border flex items-center justify-center shrink-0 mt-1 text-[11px] font-bold ${sub}`}>U</div>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>

            {loading && (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex gap-2.5 justify-start">
                <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-violet-500 to-pink-500 flex items-center justify-center shrink-0 shadow">
                  <Cpu size={13} className="text-white" />
                </div>
                <div className={`rounded-2xl rounded-tl-sm ${msgBot} px-4 py-3 flex items-center gap-2`}>
                  <Loader2 size={13} className="animate-spin text-violet-500" />
                  <span className={`text-xs ${sub}`}>Thinking…</span>
                </div>
              </motion.div>
            )}
            <div ref={chatEnd} />
          </div>
        </div>

        {/* Input dock */}
        <div className={`shrink-0 border-t ${border} ${surface} px-4 py-3`}>
          <div className="max-w-2xl mx-auto">
            <div className="flex items-center gap-2 mb-2 flex-wrap">
              <span className={`text-[10px] uppercase tracking-wider font-semibold ${muted}`}>Upload</span>
              {UPLOAD_TYPES.map((ut) => (
                <React.Fragment key={ut.label}>
                  <button onClick={() => fileRefs.current[ut.label]?.click()} disabled={!!uploading}
                    className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-all disabled:opacity-40 ${
                      uploading === ut.label
                        ? 'border-violet-400 bg-violet-500/20 text-violet-400'
                        : `${border} ${d ? 'bg-slate-800 text-slate-400 hover:border-slate-600 hover:text-slate-200' : 'bg-orange-50 text-slate-500 hover:border-orange-400 hover:text-slate-700'}`}`}>
                    {uploading === ut.label ? <Loader2 size={12} className="animate-spin" /> : ut.icon}
                    {ut.label}
                    <span className={`text-[9px] ${muted} hidden sm:inline`}>{ut.hint}</span>
                  </button>
                  <input type="file" accept={ut.accept} multiple className="hidden"
                    ref={(el) => { fileRefs.current[ut.label] = el; }}
                    onChange={(e) => handleUpload(e, ut.label)} />
                </React.Fragment>
              ))}
            </div>
            <div className={`flex items-end gap-2 rounded-xl border ${inputBg} px-3 py-2 transition-colors focus-within:border-violet-500 ${
              mode === 'explain' ? (d ? 'border-violet-800' : 'border-violet-300') :
              mode === 'summarize' ? (d ? 'border-sky-800' : 'border-sky-300') :
              mode === 'quiz' ? (d ? 'border-amber-800' : 'border-amber-300') :
              (d ? 'border-emerald-800' : 'border-emerald-300')}`}>
              <textarea ref={textarea} rows={1} value={query} onChange={onTextChange} onKeyDown={onKey}
                placeholder={currentMode.placeholder}
                className={`flex-1 resize-none bg-transparent text-sm ${txt} placeholder:${muted} focus:outline-none leading-relaxed`}
                style={{ maxHeight: 160 }} />
              <button onClick={handleQuery} disabled={loading || !query.trim()}
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-white transition-all disabled:opacity-30 ${currentMode.btn}`}>
                <Send size={14} />
              </button>
            </div>
            <p className={`mt-1.5 text-[10px] ${muted} text-center`}>Enter to send · Shift+Enter for new line · Ollama local</p>
          </div>
        </div>
      </div>
    </div>
  );
}
