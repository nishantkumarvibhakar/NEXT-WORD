import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowRight,
  Check,
  Clock,
  Copy,
  CornerDownLeft,
  History,
  Loader2,
  Moon,
  RotateCcw,
  Search,
  Sparkles,
  Sun,
  Trash2,
  Undo2,
  Wand2,
  X,
  Zap,
} from 'lucide-react'

const API_URL =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.DEV ? 'http://localhost:3000/api/predict' : '/api/predict')
const NETWORK_ERROR_MSG = import.meta.env.DEV
  ? 'Cannot reach the prediction server at localhost:3000. Make sure both the Node backend and Flask ML service are running.'
  : 'Cannot reach the prediction API right now. Please try again in a moment.'
const HISTORY_KEY = 'nextword_history_v1'
const THEME_KEY = 'nextword_theme'
const MAX_HISTORY = 8

// Seed phrases drawn from qoute_dataset.csv so the LSTM produces strong predictions
const QUICK_PROMPTS = [
  'The world as we have created',
  'It is our choices',
  'Life is what happens',
  'Try not to become a man',
  'Imperfection is beauty',
  'I have not failed',
]

// Clean Google-inspired multi-tone wordmark
const BRAND_LETTERS = [
  { char: 'N', light: 'text-[#4285F4]', dark: 'dark:text-[#8AB4F8]' },
  { char: 'e', light: 'text-[#EA4335]', dark: 'dark:text-[#F28B82]' },
  { char: 'x', light: 'text-[#FBBC05]', dark: 'dark:text-[#FDD663]' },
  { char: 't', light: 'text-[#4285F4]', dark: 'dark:text-[#8AB4F8]' },
  { char: 'W', light: 'text-[#34A853]', dark: 'dark:text-[#81C995]' },
  { char: 'o', light: 'text-[#EA4335]', dark: 'dark:text-[#F28B82]' },
  { char: 'r', light: 'text-[#FBBC05]', dark: 'dark:text-[#FDD663]' },
  { char: 'd', light: 'text-[#4285F4]', dark: 'dark:text-[#8AB4F8]' },
]

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY)
    const parsed = raw ? JSON.parse(raw) : []
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function getInitialDarkMode() {
  if (typeof document !== 'undefined') {
    return document.documentElement.classList.contains('dark')
  }
  return false
}

function normalizeSuggestions(data) {
  if (Array.isArray(data.top_predictions) && data.top_predictions.length > 0) {
    return data.top_predictions
      .filter((item) => item && typeof item.word === 'string' && item.word.trim())
      .map((item) => ({
        word: item.word.trim(),
        confidence:
          typeof item.confidence === 'number' ? item.confidence : null,
      }))
  }

  if (typeof data.predicted_word === 'string' && data.predicted_word.trim()) {
    return [{ word: data.predicted_word.trim(), confidence: null }]
  }

  return []
}

function appendWord(sentence, word) {
  const trimmed = sentence.trimEnd()
  if (!trimmed) return word
  return `${trimmed} ${word}`
}

function formatConfidence(value) {
  if (typeof value !== 'number') return null
  const pct = value * 100
  if (pct >= 10) return `${Math.round(pct)}%`
  if (pct >= 1) return `${pct.toFixed(1)}%`
  return '<1%'
}

function BrandWordmark({ compact = false, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label="Reset NextWord search"
      className={`font-display inline-flex items-baseline select-none tracking-tight cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#4285F4]/50 rounded-lg transition-transform active:scale-[0.98] ${
        compact ? 'text-xl font-bold' : 'text-5xl sm:text-6xl font-bold'
      }`}
    >
      {BRAND_LETTERS.map((letter, idx) => (
        <span key={idx} className={`${letter.light} ${letter.dark}`}>
          {letter.char}
        </span>
      ))}
    </button>
  )
}

function App() {
  const [text, setText] = useState('')
  const [suggestions, setSuggestions] = useState([])
  const [predictedFor, setPredictedFor] = useState('')
  const [activeIndex, setActiveIndex] = useState(-1)
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [isFocused, setIsFocused] = useState(false)
  const [loading, setLoading] = useState(false)
  const [extending, setExtending] = useState(false)
  const [error, setError] = useState('')
  const [latencyMs, setLatencyMs] = useState(null)
  const [autoPredict, setAutoPredict] = useState(true)
  const [darkMode, setDarkMode] = useState(getInitialDarkMode)
  const [history, setHistory] = useState(loadHistory)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [undoStack, setUndoStack] = useState([])
  const [generatedWords, setGeneratedWords] = useState([])
  const [copied, setCopied] = useState(false)

  const inputRef = useRef(null)
  const mirrorRef = useRef(null)
  const containerRef = useRef(null)
  const historyRef = useRef(null)
  const abortRef = useRef(null)
  const debounceRef = useRef(null)
  const skipNextAutoRef = useRef(false)
  const copyTimerRef = useRef(null)

  const trimmedText = text.trim()
  const topSuggestion =
    suggestions.length > 0 && predictedFor === trimmedText
      ? suggestions[0]
      : null
  const showDropdown =
    dropdownOpen &&
    trimmedText.length > 0 &&
    (suggestions.length > 0 || loading)
  const hasResult =
    trimmedText.length > 0 &&
    ((topSuggestion !== null && !showDropdown) || generatedWords.length > 0)

  // Sync dark mode class and persist preference
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
    try {
      localStorage.setItem(THEME_KEY, darkMode ? 'dark' : 'light')
    } catch {
      // Ignore storage errors
    }
  }, [darkMode])

  // Close dropdown and history popover when clicking outside
  useEffect(() => {
    const handlePointerDown = (event) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target)
      ) {
        setDropdownOpen(false)
        setActiveIndex(-1)
      }
      if (historyRef.current && !historyRef.current.contains(event.target)) {
        setHistoryOpen(false)
      }
    }

    document.addEventListener('pointerdown', handlePointerDown)
    return () => document.removeEventListener('pointerdown', handlePointerDown)
  }, [])

  // Cleanup timers and in-flight requests on unmount
  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      if (abortRef.current) abortRef.current.abort()
    }
  }, [])

  const recordHistory = useCallback((query, word) => {
    const cleanQuery = query.trim()
    if (!cleanQuery || !word) return

    setHistory((prev) => {
      const next = [
        { query: cleanQuery, word, timestamp: Date.now() },
        ...prev.filter(
          (item) => item.query.toLowerCase() !== cleanQuery.toLowerCase()
        ),
      ].slice(0, MAX_HISTORY)
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(next))
      } catch {
        // Ignore storage errors
      }
      return next
    })
  }, [])

  const runPrediction = useCallback(
    async (query, { openMenu = true, saveHistory = false } = {}) => {
      const cleanQuery = query.trim()
      if (!cleanQuery) return null

      if (abortRef.current) abortRef.current.abort()
      const controller = new AbortController()
      abortRef.current = controller

      setLoading(true)
      setError('')
      const startTime = performance.now()

      try {
        const response = await fetch(API_URL, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: cleanQuery }),
          signal: controller.signal,
        })

        let data = {}
        try {
          data = await response.json()
        } catch {
          data = {}
        }

        if (!response.ok) {
          throw new Error(data.error || 'Prediction failed')
        }

        const nextSuggestions = normalizeSuggestions(data)
        const elapsed = Math.max(1, Math.round(performance.now() - startTime))

        setSuggestions(nextSuggestions)
        setPredictedFor(cleanQuery)
        setLatencyMs(elapsed)
        setActiveIndex(-1)
        if (openMenu) setDropdownOpen(nextSuggestions.length > 0)

        if (saveHistory && nextSuggestions.length > 0) {
          recordHistory(cleanQuery, nextSuggestions[0].word)
        }

        return nextSuggestions
      } catch (err) {
        if (err.name === 'AbortError') return null
        setSuggestions([])
        setPredictedFor('')
        setError(
          err.message === 'Failed to fetch' ? NETWORK_ERROR_MSG : err.message
        )
        return null
      } finally {
        if (abortRef.current === controller) {
          setLoading(false)
        }
      }
    },
    [recordHistory]
  )

  // Live debounced search-engine autocomplete
  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current)

    if (!autoPredict || !trimmedText) {
      return
    }

    if (skipNextAutoRef.current) {
      skipNextAutoRef.current = false
      return
    }

    debounceRef.current = setTimeout(() => {
      runPrediction(trimmedText, { openMenu: true, saveHistory: false })
    }, 320)

    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
    }
  }, [trimmedText, autoPredict, runPrediction])

  const handleInputChange = (e) => {
    const value = e.target.value
    setText(value)
    setError('')
    setGeneratedWords([])

    if (!value.trim()) {
      if (abortRef.current) abortRef.current.abort()
      setSuggestions([])
      setPredictedFor('')
      setDropdownOpen(false)
      setActiveIndex(-1)
      setLoading(false)
      setLatencyMs(null)
    } else if (autoPredict) {
      setDropdownOpen(true)
    }

    if (mirrorRef.current) {
      mirrorRef.current.scrollLeft = e.target.scrollLeft
    }
  }

  const handleInputScroll = (e) => {
    if (mirrorRef.current) {
      mirrorRef.current.scrollLeft = e.target.scrollLeft
    }
  }

  const acceptSuggestion = (word) => {
    if (!word) return
    const currentTrimmed = text.trim()
    setUndoStack((prev) => [...prev.slice(-14), text])
    const updated = `${appendWord(text, word)} `
    skipNextAutoRef.current = true
    setText(updated)
    setGeneratedWords((prev) => [...prev, word])
    setActiveIndex(-1)
    setError('')
    recordHistory(currentTrimmed, word)

    inputRef.current?.focus()
    runPrediction(updated.trim(), { openMenu: true, saveHistory: false })
  }

  const handleSubmit = (e) => {
    if (e) e.preventDefault()
    if (!trimmedText || loading || extending) return

    if (showDropdown && activeIndex >= 0 && suggestions[activeIndex]) {
      acceptSuggestion(suggestions[activeIndex].word)
      return
    }

    if (debounceRef.current) clearTimeout(debounceRef.current)
    runPrediction(trimmedText, { openMenu: true, saveHistory: true })
  }

  const handleAutoExtend = async (count = 3) => {
    if (!trimmedText || loading || extending) return
    if (debounceRef.current) clearTimeout(debounceRef.current)
    if (abortRef.current) abortRef.current.abort()

    setExtending(true)
    setError('')
    setDropdownOpen(false)
    setUndoStack((prev) => [...prev.slice(-14), text])

    let running = text.trim()
    const added = []

    try {
      for (let i = 0; i < count; i += 1) {
        const response = await fetch(API_URL, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: running }),
        })

        let data = {}
        try {
          data = await response.json()
        } catch {
          data = {}
        }

        if (!response.ok) {
          throw new Error(data.error || 'Prediction failed')
        }

        const list = normalizeSuggestions(data)
        const nextWord = list[0]?.word
        if (!nextWord) break

        running = appendWord(running, nextWord)
        added.push(nextWord)

        skipNextAutoRef.current = true
        setText(running)
        setGeneratedWords([...added])
        setSuggestions(list)
        setPredictedFor(running)
      }

      if (added.length > 0) {
        recordHistory(text.trim(), added[0])
        // Fetch suggestions for the new end of the sentence
        runPrediction(running, { openMenu: false, saveHistory: false })
      }
    } catch (err) {
      setError(
        err.message === 'Failed to fetch' ? NETWORK_ERROR_MSG : err.message
      )
    } finally {
      setExtending(false)
      inputRef.current?.focus()
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'ArrowDown' && showDropdown && suggestions.length > 0) {
      e.preventDefault()
      setActiveIndex((prev) =>
        prev < suggestions.length - 1 ? prev + 1 : 0
      )
      return
    }

    if (e.key === 'ArrowUp' && showDropdown && suggestions.length > 0) {
      e.preventDefault()
      setActiveIndex((prev) =>
        prev > 0 ? prev - 1 : suggestions.length - 1
      )
      return
    }

    if (e.key === 'Tab' && topSuggestion && !loading && !extending) {
      e.preventDefault()
      acceptSuggestion(topSuggestion.word)
      return
    }

    if (
      e.key === 'ArrowRight' &&
      topSuggestion &&
      !loading &&
      !extending &&
      e.currentTarget.selectionStart === text.length &&
      e.currentTarget.selectionEnd === text.length
    ) {
      e.preventDefault()
      acceptSuggestion(topSuggestion.word)
      return
    }

    if (e.key === 'Escape') {
      setDropdownOpen(false)
      setActiveIndex(-1)
    }
  }

  const handleQuickPrompt = (phrase) => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    skipNextAutoRef.current = true
    setText(phrase)
    setGeneratedWords([])
    setUndoStack([])
    setError('')
    setHistoryOpen(false)
    inputRef.current?.focus()
    runPrediction(phrase, { openMenu: true, saveHistory: true })
  }

  const handleClear = () => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    if (abortRef.current) abortRef.current.abort()
    setText('')
    setSuggestions([])
    setPredictedFor('')
    setDropdownOpen(false)
    setActiveIndex(-1)
    setError('')
    setGeneratedWords([])
    setUndoStack([])
    setLatencyMs(null)
    setLoading(false)
    inputRef.current?.focus()
  }

  const handleUndo = () => {
    if (undoStack.length === 0) return
    const previous = undoStack[undoStack.length - 1]
    setUndoStack((prev) => prev.slice(0, -1))
    setGeneratedWords((prev) => prev.slice(0, -1))
    skipNextAutoRef.current = true
    setText(previous)
    if (previous.trim()) {
      runPrediction(previous.trim(), { openMenu: true, saveHistory: false })
    } else {
      setSuggestions([])
      setPredictedFor('')
      setDropdownOpen(false)
    }
    inputRef.current?.focus()
  }

  const handleCopy = async () => {
    const fullText =
      topSuggestion && generatedWords.length === 0
        ? appendWord(text, topSuggestion.word)
        : text.trim()
    if (!fullText) return
    try {
      await navigator.clipboard.writeText(fullText)
      setCopied(true)
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      copyTimerRef.current = setTimeout(() => setCopied(false), 1800)
    } catch {
      // Ignore clipboard failure
    }
  }

  const clearHistory = () => {
    setHistory([])
    try {
      localStorage.removeItem(HISTORY_KEY)
    } catch {
      // Ignore storage errors
    }
  }

  const ghostText =
    topSuggestion && !loading && !extending && trimmedText
      ? `${text.endsWith(' ') ? '' : ' '}${topSuggestion.word}`
      : ''

  const previewBase = text.trim()

  return (
    <div className="min-h-screen flex flex-col bg-white dark:bg-[#202124] text-[#202124] dark:text-[#E8EAED] transition-colors duration-200">
      {/* Minimal Top Search-Engine Bar */}
      <header className="w-full px-4 sm:px-6 h-16 flex items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-3 min-w-0">
          <span className="inline-flex items-center gap-2 text-xs font-medium text-[#5F6368] dark:text-[#9AA0A6] bg-[#F1F3F4] dark:bg-[#303134] px-3 py-1.5 rounded-full">
            <span
              className={`size-1.5 rounded-full ${
                error
                  ? 'bg-[#EA4335]'
                  : loading || extending
                    ? 'bg-[#FBBC05] animate-pulse'
                    : 'bg-[#34A853]'
              }`}
            />
            LSTM + GRU · KN-4 Hybrid
          </span>
        </div>

        <nav className="flex items-center gap-2">
          {/* Instant Auto-Predict Toggle */}
          <button
            type="button"
            onClick={() => setAutoPredict((prev) => !prev)}
            aria-pressed={autoPredict}
            title="Toggle instant predictions as you type"
            className={`inline-flex items-center gap-1.5 h-9 px-3 rounded-full text-xs font-medium transition-colors cursor-pointer ${
              autoPredict
                ? 'bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#8AB4F8]/15 dark:text-[#8AB4F8]'
                : 'text-[#5F6368] dark:text-[#9AA0A6] hover:bg-[#F1F3F4] dark:hover:bg-[#303134]'
            }`}
          >
            <Zap className="size-3.5" />
            <span className="hidden sm:inline">Instant</span>
            <span className="hidden sm:inline font-semibold">
              {autoPredict ? 'ON' : 'OFF'}
            </span>
          </button>

          {/* Search History Popover Trigger */}
          <div ref={historyRef} className="relative">
            <button
              type="button"
              onClick={() => setHistoryOpen((prev) => !prev)}
              aria-expanded={historyOpen}
              aria-label="Recent predictions"
              className="inline-flex items-center gap-1.5 h-9 px-3 rounded-full text-xs font-medium text-[#5F6368] dark:text-[#9AA0A6] hover:bg-[#F1F3F4] dark:hover:bg-[#303134] transition-colors cursor-pointer"
            >
              <History className="size-4" />
              <span className="hidden sm:inline">History</span>
              {history.length > 0 && (
                <span className="min-w-4 h-4 px-1 inline-flex items-center justify-center rounded-full bg-[#F1F3F4] dark:bg-[#3C4043] text-[10px] font-semibold text-[#3C4043] dark:text-[#E8EAED]">
                  {history.length}
                </span>
              )}
            </button>

            {historyOpen && (
              <div className="absolute right-0 mt-2 w-80 max-w-[calc(100vw-2rem)] rounded-2xl bg-white dark:bg-[#303134] border border-[#DADCE0] dark:border-[#3C4043] shadow-xl z-40 overflow-hidden animate-dropdown-reveal">
                <div className="flex items-center justify-between px-4 py-3 border-b border-[#E8EAED] dark:border-[#3C4043]">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#5F6368] dark:text-[#9AA0A6]">
                    Recent Predictions
                  </span>
                  {history.length > 0 && (
                    <button
                      type="button"
                      onClick={clearHistory}
                      className="inline-flex items-center gap-1 text-xs text-[#5F6368] dark:text-[#9AA0A6] hover:text-[#EA4335] dark:hover:text-[#F28B82] transition-colors cursor-pointer"
                    >
                      <Trash2 className="size-3.5" />
                      Clear
                    </button>
                  )}
                </div>

                {history.length === 0 ? (
                  <div className="px-4 py-8 text-center text-sm text-[#70757A] dark:text-[#9AA0A6]">
                    Your recent sentence predictions will appear here.
                  </div>
                ) : (
                  <ul className="max-h-72 overflow-y-auto divide-y divide-[#F1F3F4] dark:divide-[#3C4043]/60">
                    {history.map((item) => (
                      <li key={`${item.query}-${item.timestamp}`}>
                        <button
                          type="button"
                          onClick={() => handleQuickPrompt(item.query)}
                          className="w-full px-4 py-2.5 flex items-center gap-3 text-left hover:bg-[#F8F9FA] dark:hover:bg-[#3C4043]/60 transition-colors cursor-pointer"
                        >
                          <Clock className="size-3.5 shrink-0 text-[#9AA0A6]" />
                          <span className="truncate text-sm text-[#3C4043] dark:text-[#E8EAED]">
                            {item.query}{' '}
                            <span className="font-semibold text-[#1A73E8] dark:text-[#8AB4F8]">
                              {item.word}
                            </span>
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={() => setDarkMode((prev) => !prev)}
            aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            className="size-9 rounded-full inline-flex items-center justify-center text-[#5F6368] dark:text-[#9AA0A6] hover:bg-[#F1F3F4] dark:hover:bg-[#303134] transition-colors cursor-pointer"
          >
            {darkMode ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </button>
        </nav>
      </header>

      {/* Main Centered Search Engine Canvas */}
      <main className="flex-1 w-full flex flex-col items-center px-4 sm:px-6 pt-[9vh] sm:pt-[12vh] pb-12">
        {/* Wordmark Hero */}
        <div className="text-center mb-8">
          <BrandWordmark onClick={handleClear} />
          <p className="mt-2.5 text-sm text-[#5F6368] dark:text-[#9AA0A6]">
            Search-style next word prediction powered by an LSTM neural network
          </p>
        </div>

        {/* Omnibox Search Bar + Seamless Attached Autocomplete Dropdown */}
        <div ref={containerRef} className="w-full max-w-[660px] relative z-20">
          <form onSubmit={handleSubmit} role="search" autoComplete="off">
            <div
              className={`relative flex items-center bg-white dark:bg-[#303134] border transition-all duration-150 ${
                showDropdown
                  ? 'rounded-t-[26px] rounded-b-none border-[#DFE1E5] dark:border-[#3C4043] border-b-transparent search-box-shadow-active'
                  : `rounded-full ${
                      isFocused
                        ? 'border-[#DFE1E5] dark:border-[#5F6368] search-box-shadow-active'
                        : 'border-[#DFE1E5] dark:border-[#5F6368]/70 search-box-shadow'
                    }`
              }`}
            >
              {/* Leading Search / Loading Icon */}
              <div className="pl-5 pr-3 flex items-center justify-center text-[#9AA0A6] shrink-0">
                {loading || extending ? (
                  <Loader2 className="size-[18px] animate-spin text-[#4285F4] dark:text-[#8AB4F8]" />
                ) : (
                  <Search className="size-[18px]" />
                )}
              </div>

              {/* Input with Pixel-Matched Inline Ghost Autocomplete */}
              <div className="relative flex-1 min-w-0 h-[52px] flex items-center">
                <div
                  ref={mirrorRef}
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-0 flex items-center overflow-hidden whitespace-pre text-[16px] leading-[52px]"
                >
                  <span className="invisible">{text}</span>
                  {ghostText && (
                    <span className="text-[#9AA0A6] dark:text-[#80868B]">
                      {ghostText}
                    </span>
                  )}
                </div>

                <input
                  ref={inputRef}
                  type="text"
                  value={text}
                  onChange={handleInputChange}
                  onScroll={handleInputScroll}
                  onFocus={() => {
                    setIsFocused(true)
                    if (trimmedText && suggestions.length > 0) {
                      setDropdownOpen(true)
                    }
                  }}
                  onBlur={() => setIsFocused(false)}
                  onKeyDown={handleKeyDown}
                  placeholder="Start typing a sentence..."
                  aria-label="Enter a sentence to predict the next word"
                  aria-expanded={showDropdown}
                  aria-autocomplete="list"
                  aria-controls="prediction-listbox"
                  aria-activedescendant={
                    showDropdown && activeIndex >= 0
                      ? `prediction-option-${activeIndex}`
                      : undefined
                  }
                  role="combobox"
                  className="relative z-10 w-full h-full bg-transparent text-[16px] text-[#202124] dark:text-[#E8EAED] placeholder:text-[#70757A] dark:placeholder:text-[#9AA0A6] outline-none"
                />
              </div>

              {/* Trailing Inline Controls */}
              <div className="pr-2.5 pl-2 flex items-center gap-1.5 shrink-0">
                {ghostText && (
                  <button
                    type="button"
                    onClick={() => acceptSuggestion(topSuggestion.word)}
                    title="Press Tab to accept prediction"
                    className="hidden sm:inline-flex items-center px-2 py-0.5 rounded-md border border-[#DADCE0] dark:border-[#5F6368] text-[11px] font-medium text-[#5F6368] dark:text-[#BDC1C6] hover:bg-[#F1F3F4] dark:hover:bg-[#3C4043] transition-colors cursor-pointer"
                  >
                    Tab
                  </button>
                )}

                {text && (
                  <>
                    <button
                      type="button"
                      onClick={handleClear}
                      aria-label="Clear sentence"
                      className="size-8 rounded-full inline-flex items-center justify-center text-[#70757A] dark:text-[#9AA0A6] hover:bg-[#F1F3F4] dark:hover:bg-[#3C4043] transition-colors cursor-pointer"
                    >
                      <X className="size-4" />
                    </button>
                    <span className="h-5 w-px bg-[#DADCE0] dark:bg-[#5F6368]/60" />
                  </>
                )}

                <button
                  type="submit"
                  disabled={!trimmedText || loading || extending}
                  aria-label="Predict next word"
                  className="size-9 rounded-full inline-flex items-center justify-center text-[#4285F4] dark:text-[#8AB4F8] hover:bg-[#E8F0FE] dark:hover:bg-[#8AB4F8]/15 disabled:opacity-35 disabled:hover:bg-transparent transition-colors cursor-pointer"
                >
                  <Sparkles className="size-[18px]" />
                </button>
              </div>
            </div>
          </form>

          {/* Attached Search-Engine Autocomplete Dropdown */}
          {showDropdown && (
            <div className="absolute left-0 right-0 bg-white dark:bg-[#303134] border border-t-0 border-[#DFE1E5] dark:border-[#3C4043] rounded-b-[26px] search-box-shadow-active overflow-hidden animate-dropdown-reveal">
              <div className="mx-4 border-t border-[#E8EAED] dark:border-[#3C4043]" />

              {loading && suggestions.length === 0 ? (
                <div className="px-5 py-4 flex items-center gap-3 text-sm text-[#70757A] dark:text-[#9AA0A6]">
                  <Loader2 className="size-4 animate-spin text-[#4285F4] dark:text-[#8AB4F8]" />
                  <span>Predicting next words…</span>
                </div>
              ) : (
                <ul
                  id="prediction-listbox"
                  role="listbox"
                  aria-label="Predicted next words"
                  className="py-2"
                >
                  {suggestions.map((item, idx) => {
                    const isActive = idx === activeIndex
                    const pctLabel = formatConfidence(item.confidence)
                    const barWidth =
                      typeof item.confidence === 'number'
                        ? Math.max(4, Math.min(100, Math.round(item.confidence * 100)))
                        : 0

                    return (
                      <li
                        key={`${item.word}-${idx}`}
                        id={`prediction-option-${idx}`}
                        role="option"
                        aria-selected={isActive}
                      >
                        <button
                          type="button"
                          onMouseEnter={() => setActiveIndex(idx)}
                          onMouseDown={(e) => {
                            // Prevent input blur before click registers
                            e.preventDefault()
                            acceptSuggestion(item.word)
                          }}
                          className={`w-full px-5 py-2.5 flex items-center justify-between gap-4 text-left transition-colors cursor-pointer ${
                            isActive
                              ? 'bg-[#F1F3F4] dark:bg-[#3C4043]'
                              : 'hover:bg-[#F8F9FA] dark:hover:bg-[#3C4043]/60'
                          }`}
                        >
                          <div className="flex items-center gap-3 min-w-0">
                            {idx === 0 ? (
                              <Sparkles className="size-4 shrink-0 text-[#4285F4] dark:text-[#8AB4F8]" />
                            ) : (
                              <Search className="size-4 shrink-0 text-[#9AA0A6]" />
                            )}
                            <span className="truncate text-[15px] text-[#5F6368] dark:text-[#BDC1C6]">
                              {previewBase}{' '}
                              <span className="font-semibold text-[#202124] dark:text-white">
                                {item.word}
                              </span>
                            </span>
                          </div>

                          <div className="flex items-center gap-2.5 shrink-0">
                            {idx === 0 && (
                              <span className="hidden sm:inline-flex text-[11px] font-medium px-2 py-0.5 rounded-full bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#8AB4F8]/15 dark:text-[#8AB4F8]">
                                Top match
                              </span>
                            )}
                            {pctLabel && (
                              <div className="flex items-center gap-2">
                                <div className="hidden sm:block w-14 h-1.5 rounded-full bg-[#E8EAED] dark:bg-[#202124] overflow-hidden">
                                  <div
                                    className={`h-full rounded-full transition-all duration-300 ${
                                      idx === 0
                                        ? 'bg-[#4285F4] dark:bg-[#8AB4F8]'
                                        : 'bg-[#9AA0A6] dark:bg-[#5F6368]'
                                    }`}
                                    style={{ width: `${barWidth}%` }}
                                  />
                                </div>
                                <span className="w-9 text-right text-xs font-medium tabular-nums text-[#5F6368] dark:text-[#9AA0A6]">
                                  {pctLabel}
                                </span>
                              </div>
                            )}
                          </div>
                        </button>
                      </li>
                    )
                  })}
                </ul>
              )}

              <div className="px-5 py-2 bg-[#F8F9FA] dark:bg-[#28292C] border-t border-[#E8EAED] dark:border-[#3C4043] flex items-center justify-between text-[11px] text-[#70757A] dark:text-[#9AA0A6]">
                <span className="inline-flex items-center gap-3">
                  <span className="inline-flex items-center gap-1">
                    <kbd className="px-1.5 py-0.5 rounded bg-white dark:bg-[#3C4043] border border-[#DADCE0] dark:border-[#5F6368] font-sans text-[10px]">
                      Click
                    </kbd>{' '}
                    or{' '}
                    <kbd className="px-1.5 py-0.5 rounded bg-white dark:bg-[#3C4043] border border-[#DADCE0] dark:border-[#5F6368] font-sans text-[10px]">
                      Tab
                    </kbd>{' '}
                    to append word
                  </span>
                  <span className="hidden sm:inline-flex items-center gap-1">
                    <CornerDownLeft className="size-3" /> Enter to predict
                  </span>
                </span>
                {latencyMs !== null && !loading && (
                  <span className="tabular-nums">{latencyMs} ms</span>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Classic Search-Engine Action Buttons */}
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={handleSubmit}
            disabled={!trimmedText || loading || extending}
            className="h-9 px-5 rounded-md text-sm font-medium bg-[#F8F9FA] dark:bg-[#303134] text-[#3C4043] dark:text-[#E8EAED] border border-transparent hover:border-[#DADCE0] dark:hover:border-[#5F6368] hover:shadow-sm disabled:opacity-50 disabled:pointer-events-none transition-all cursor-pointer inline-flex items-center gap-2"
          >
            {loading ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <Sparkles className="size-3.5 text-[#4285F4] dark:text-[#8AB4F8]" />
            )}
            Predict Next
          </button>

          <button
            type="button"
            onClick={() => handleAutoExtend(3)}
            disabled={!trimmedText || loading || extending}
            className="h-9 px-5 rounded-md text-sm font-medium bg-[#F8F9FA] dark:bg-[#303134] text-[#3C4043] dark:text-[#E8EAED] border border-transparent hover:border-[#DADCE0] dark:hover:border-[#5F6368] hover:shadow-sm disabled:opacity-50 disabled:pointer-events-none transition-all cursor-pointer inline-flex items-center gap-2"
          >
            {extending ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <Wand2 className="size-3.5 text-[#34A853] dark:text-[#81C995]" />
            )}
            {extending ? 'Extending…' : 'Auto-Extend (+3)'}
          </button>
        </div>

        {/* Error Message */}
        {error && (
          <div
            role="alert"
            className="mt-6 w-full max-w-[660px] rounded-2xl border border-[#EA4335]/30 bg-[#FCE8E6]/60 dark:bg-[#F28B82]/10 dark:border-[#F28B82]/30 px-4 py-3.5 flex items-start gap-3 animate-result-reveal"
          >
            <AlertCircle className="size-4 text-[#D93025] dark:text-[#F28B82] shrink-0 mt-0.5" />
            <div className="flex-1 text-sm text-[#A50E0E] dark:text-[#FAD2CF]">
              {error}
            </div>
            <button
              type="button"
              onClick={() =>
                runPrediction(trimmedText, { openMenu: true, saveHistory: true })
              }
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#D93025] dark:text-[#F28B82] hover:underline shrink-0 cursor-pointer"
            >
              <RotateCcw className="size-3.5" />
              Retry
            </button>
          </div>
        )}

        {/* Search-Result Style Sentence Preview Card (shown when dropdown closed) */}
        {hasResult && !error && (
          <section
            aria-label="Prediction result"
            className="mt-7 w-full max-w-[660px] rounded-2xl bg-[#F8F9FA] dark:bg-[#303134]/70 border border-[#E8EAED] dark:border-[#3C4043] p-5 animate-result-reveal"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2 text-xs font-medium text-[#5F6368] dark:text-[#9AA0A6]">
                <span className="text-[#1A73E8] dark:text-[#8AB4F8] font-semibold">
                  {generatedWords.length > 0 ? 'Composed Sentence' : 'Top Prediction'}
                </span>
                {latencyMs !== null && (
                  <>
                    <span>·</span>
                    <span className="tabular-nums">{latencyMs} ms</span>
                  </>
                )}
              </div>

              <div className="flex items-center gap-1.5">
                {undoStack.length > 0 && (
                  <button
                    type="button"
                    onClick={handleUndo}
                    className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium text-[#5F6368] dark:text-[#BDC1C6] hover:bg-[#E8EAED] dark:hover:bg-[#3C4043] transition-colors cursor-pointer"
                  >
                    <Undo2 className="size-3.5" />
                    Undo
                  </button>
                )}

                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1 h-7 px-2.5 rounded-full text-xs font-medium text-[#5F6368] dark:text-[#BDC1C6] hover:bg-[#E8EAED] dark:hover:bg-[#3C4043] transition-colors cursor-pointer"
                >
                  {copied ? (
                    <>
                      <Check className="size-3.5 text-[#34A853]" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="size-3.5" />
                      Copy
                    </>
                  )}
                </button>
              </div>
            </div>

            <p className="text-lg sm:text-xl leading-relaxed text-[#202124] dark:text-[#E8EAED]">
              {generatedWords.length > 0 ? (
                <>
                  {(() => {
                    const words = text.trim().split(/\s+/)
                    const tailCount = Math.min(generatedWords.length, words.length)
                    const head = words.slice(0, words.length - tailCount).join(' ')
                    const tail = words.slice(words.length - tailCount).join(' ')
                    return (
                      <>
                        {head && <span>{head} </span>}
                        <span className="px-2 py-0.5 rounded-lg bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#8AB4F8]/20 dark:text-[#8AB4F8] font-semibold">
                          {tail}
                        </span>
                      </>
                    )
                  })()}
                </>
              ) : (
                <>
                  <span>{previewBase} </span>
                  {topSuggestion && (
                    <span className="inline-flex items-baseline gap-1.5 px-2.5 py-0.5 rounded-lg bg-[#E6F4EA] text-[#137333] dark:bg-[#81C995]/20 dark:text-[#81C995] font-semibold">
                      {topSuggestion.word}
                    </span>
                  )}
                </>
              )}
            </p>

            {/* Quick follow-up chips */}
            {suggestions.length > 0 && (
              <div className="mt-4 pt-3.5 border-t border-[#E8EAED] dark:border-[#3C4043] flex flex-wrap items-center gap-2">
                <span className="text-xs text-[#70757A] dark:text-[#9AA0A6] mr-1">
                  Next:
                </span>
                {suggestions.map((item, idx) => (
                  <button
                    key={`chip-${item.word}-${idx}`}
                    type="button"
                    onClick={() => acceptSuggestion(item.word)}
                    className={`inline-flex items-center gap-1.5 h-7 px-3 rounded-full text-xs font-medium border transition-colors cursor-pointer ${
                      idx === 0
                        ? 'border-[#4285F4]/40 bg-white dark:bg-[#202124] text-[#1A73E8] dark:text-[#8AB4F8] hover:bg-[#E8F0FE] dark:hover:bg-[#8AB4F8]/15'
                        : 'border-[#DADCE0] dark:border-[#5F6368] bg-white dark:bg-[#202124] text-[#3C4043] dark:text-[#E8EAED] hover:bg-[#F1F3F4] dark:hover:bg-[#3C4043]'
                    }`}
                  >
                    <span>{item.word}</span>
                    {formatConfidence(item.confidence) && (
                      <span className="text-[10px] opacity-70 tabular-nums">
                        {formatConfidence(item.confidence)}
                      </span>
                    )}
                    <ArrowRight className="size-3 opacity-60" />
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {/* Trending / Quick-Try Seed Phrases */}
        {!hasResult && (
          <div className="mt-10 w-full max-w-[660px] text-center">
            <p className="text-xs font-medium uppercase tracking-wider text-[#70757A] dark:text-[#9AA0A6] mb-3">
              Try a quote starter
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2">
              {QUICK_PROMPTS.map((phrase) => (
                <button
                  key={phrase}
                  type="button"
                  onClick={() => handleQuickPrompt(phrase)}
                  className="inline-flex items-center gap-1.5 h-8 px-3.5 rounded-full text-xs font-medium bg-white dark:bg-[#303134] border border-[#DADCE0] dark:border-[#3C4043] text-[#3C4043] dark:text-[#BDC1C6] hover:border-[#4285F4]/50 hover:text-[#1A73E8] dark:hover:border-[#8AB4F8]/50 dark:hover:text-[#8AB4F8] transition-colors cursor-pointer"
                >
                  <Search className="size-3 opacity-60" />
                  {phrase}
                </button>
              ))}
            </div>
          </div>
        )}
      </main>

      {/* Subtle Search-Engine Footer */}
      <footer className="w-full px-6 py-3.5 border-t border-[#E8EAED] dark:border-[#3C4043]/60 bg-[#F2F2F2] dark:bg-[#171717] flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#70757A] dark:text-[#9AA0A6]">
        <span>Powered by Tied-LSTM + Tied-GRU + Kneser-Ney 4-gram</span>
        <div className="flex items-center gap-4">
          <span>
            <kbd className="font-semibold text-[#5F6368] dark:text-[#BDC1C6]">Tab</kbd>{' '}
            Accept
          </span>
          <span>
            <kbd className="font-semibold text-[#5F6368] dark:text-[#BDC1C6]">↑↓</kbd>{' '}
            Navigate
          </span>
          <span>
            <kbd className="font-semibold text-[#5F6368] dark:text-[#BDC1C6]">Enter</kbd>{' '}
            Predict
          </span>
        </div>
      </footer>
    </div>
  )
}

export default App
