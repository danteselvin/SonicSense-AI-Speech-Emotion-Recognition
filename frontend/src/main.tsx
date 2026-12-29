import '@fontsource-variable/manrope'
import './styles.css'
import { useEffect, useState, type ComponentType } from 'react'
import { createRoot } from 'react-dom/client'
import { AudioLines, BookOpen, ChartNoAxesCombined, ChevronRight, CircleHelp, GitFork, Menu, PanelTop, ShieldCheck, X } from 'lucide-react'
import { getReadiness } from './api'
import { Analytics } from './Analytics'
import { About, Pipeline, Samples } from './ReferencePages'
import { Studio, type IncomingSample } from './Studio'

const pages = {
  studio: { title: 'Audio Studio', icon: AudioLines, description: 'Record or upload short speech to explore its acoustic expression.' },
  samples: { title: 'Sample Library', icon: BookOpen, description: 'Preview approved recordings and send them through the analysis pipeline.' },
  analytics: { title: 'Model Analytics', icon: ChartNoAxesCombined, description: 'Inspect the frozen speaker-independent evaluation and measured inference performance.' },
  pipeline: { title: 'How It Works', icon: GitFork, description: 'Follow the signal from a speech recording to ranked expression scores.' },
  about: { title: 'About & Limitations', icon: CircleHelp, description: 'Understand what the model measures, how audio is handled, and where the evidence ends.' },
} satisfies Record<string, { title: string; icon: ComponentType<{ size?: number }>; description: string }>

type Page = keyof typeof pages

function currentPage(): Page {
  const route = window.location.hash.slice(1)
  return Object.hasOwn(pages, route) ? route as Page : 'studio'
}

function App() {
  const [page, setPage] = useState<Page>(currentPage)
  const [menuOpen, setMenuOpen] = useState(false)
  const [readiness, setReadiness] = useState<'checking' | 'ready' | 'offline'>('checking')
  const [version, setVersion] = useState('')
  const [incoming, setIncoming] = useState<IncomingSample | null>(null)
  const selected = pages[page]

  useEffect(() => {
    function onHashChange() {
      const next = currentPage()
      setPage(next)
      setMenuOpen(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => { document.title = `SonicSense AI · ${selected.title}` }, [selected.title])

  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    async function checkService() {
      try {
        const status = await getReadiness(AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]))
        if (!controller.signal.aborted) { setReadiness('ready'); setVersion(status.model_version) }
      } catch {
        if (!controller.signal.aborted) setReadiness('offline')
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(() => void checkService(), 6000)
      }
    }
    void checkService()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [])

  function openStudio() { window.location.hash = 'studio' }
  function selectSample(file: Blob, title: string, analyze: boolean) { setIncoming({ file, title, analyze }); openStudio() }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip to content</a>
      <aside className={`sidebar ${menuOpen ? 'menu-open' : ''}`}>
        <a className="brand" href="#studio" aria-label="SonicSense AI Audio Studio">
          <span className="brand-icon"><AudioLines size={25} strokeWidth={2.4} /></span>
          <span><strong>SonicSense <em>AI</em></strong><small>Speech Expression Studio</small></span>
        </a>
        <nav aria-label="Application">
          {(Object.entries(pages) as [Page, typeof selected][]).map(([name, item]) => <a
            key={name} href={`#${name}`} aria-current={page === name ? 'page' : undefined}
            onClick={() => setMenuOpen(false)}><item.icon size={17} /> <span>{item.title}</span>{page === name && <ChevronRight size={14} className="nav-arrow" />}</a>)}
        </nav>
        <div className="sidebar-footer">
          <div className="model-state"><i className={readiness} /><div><strong>{readiness === 'ready' ? 'Inference ready' : readiness === 'checking' ? 'Checking service' : 'Service offline'}</strong><span>{version ? `Model · ${version.slice(0, 8)}` : 'Local inference service'}</span></div></div>
          <a href="#about" className="privacy-link"><ShieldCheck size={15} /> Privacy & research use</a>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <button className="icon-button menu-button" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={menuOpen} onClick={() => setMenuOpen(value => !value)}>{menuOpen ? <X size={21} /> : <Menu size={21} />}</button>
          <a href="#studio" className="mobile-brand"><AudioLines size={17} /> SonicSense <em>AI</em></a>
          <div className="breadcrumbs"><PanelTop size={15} /><span>Workspace</span><ChevronRight size={13} /><strong>{selected.title}</strong></div>
          <span className={`service-chip ${readiness}`} role="status"><i />{readiness === 'ready' ? 'API connected' : readiness === 'checking' ? 'Connecting' : 'API offline'}</span>
        </header>
        <main id="main-content" tabIndex={-1} className="main-content">
          <div className="page-header"><div><h1>{selected.title}</h1><p>{selected.description}</p></div>{page === 'studio' && <a className="research-chip" href="#about"><ShieldCheck size={15} /> Research use</a>}</div>
          <div hidden={page !== 'studio'}><Studio active={page === 'studio'} incoming={incoming} clearIncoming={() => setIncoming(null)} /></div>
          {page === 'samples' && <Samples onSample={selectSample} openStudio={openStudio} />}
          {page === 'analytics' && <Analytics readiness={readiness} />}
          {page === 'pipeline' && <Pipeline />}
          {page === 'about' && <About />}
        </main>
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
