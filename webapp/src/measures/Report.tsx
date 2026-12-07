import { useEffect, useRef, useState } from 'react'
import type { MouseEvent } from 'react'
import { downloadUrl } from '../api'
import { Empty } from '../components'
import { useShared } from './data'
import { Choice, Waiting } from './parts'

/** A written report of the project (stainid.yaml `results.documents`), shown under a tab of its own. */
export type ReportDoc = { id: number; tab: string; title: string; path: string; exists: boolean; modified: number | null }
type Heading = { level: number; text: string; id: string }
type Rendered = { id: number; title: string; path: string; modified: number; html: string; toc: Heading[] }

/** The tabs the reports add, in the order stainid.yaml first names them. */
export function reportTabs(docs: ReportDoc[]): string[] {
  return [...new Set(docs.map((d) => d.tab))]
}

/** One report tab: a picker when several documents share it, then the chosen one. `chosen` is a document id. */
export function ReportTab({ docs, chosen, onChoose, onOpen, anchor }: {
  docs: ReportDoc[]; chosen: number; onChoose: (id: number) => void; onOpen: (id: number, anchor: string) => void; anchor: string
}) {
  const doc = docs.find((d) => d.id === chosen) ?? docs[0]
  return (
    <div className="report">
      {docs.length > 1 && (
        <div className="row report-picker">
          <Choice label="Document" value={String(doc.id)} options={docs.map((d) => [String(d.id), d.title] as [string, string])} onChange={(v) => onChoose(Number(v))} />
        </div>
      )}
      {doc.exists ? <ReportView key={doc.id} id={doc.id} onOpen={onOpen} anchor={anchor} /> : (
        <Empty><p style={{ margin: 0 }}><b>{doc.title}</b> is listed in the project settings, but <code>{doc.path}</code> does not exist yet.</p></Empty>
      )}
    </div>
  )
}

function ReportView({ id, onOpen, anchor }: { id: number; onOpen: (id: number, anchor: string) => void; anchor: string }) {
  const state = useShared<Rendered>(`/api/results/documents/${id}`)
  return (
    <Waiting state={state} label="Reading the report…">
      {(doc) => <ReportBody doc={doc} onOpen={onOpen} anchor={anchor} />}
    </Waiting>
  )
}

function ReportBody({ doc, onOpen, anchor }: { doc: Rendered; onOpen: (id: number, anchor: string) => void; anchor: string }) {
  const body = useRef<HTMLDivElement>(null)
  const [zoom, setZoom] = useState<{ src: string; alt: string } | null>(null)  // a picture shown at full size
  useEffect(() => {
    if (!zoom) return
    const close = (e: KeyboardEvent) => { if (e.key === 'Escape') setZoom(null) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [zoom])
  // the server writes project files as stainid-file:<path>: load them through this server (and this project)
  useEffect(() => {
    const root = body.current
    if (!root) return
    root.querySelectorAll<HTMLImageElement>('img[src^="stainid-file:"]').forEach((img) => { img.src = downloadUrl(img.getAttribute('src')!.slice(13)) })
    root.querySelectorAll<HTMLAnchorElement>('a[href^="stainid-file:"]').forEach((a) => { a.href = downloadUrl(a.getAttribute('href')!.slice(13)) })
    if (anchor) root.querySelector(`[id="${CSS.escape(anchor)}"]`)?.scrollIntoView({ block: 'start' })
  }, [doc, anchor])
  const jump = (id: string) => body.current?.querySelector(`[id="${CSS.escape(id)}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  const click = (event: MouseEvent<HTMLDivElement>) => {
    const picture = event.target as HTMLElement
    if (picture instanceof HTMLImageElement && !picture.closest('a')) {
      setZoom({ src: picture.src, alt: picture.alt })
      return
    }
    const link = (event.target as HTMLElement).closest('a')
    const href = link?.getAttribute('href') ?? ''
    if (href.startsWith('#')) {
      event.preventDefault()
      jump(decodeURIComponent(href.slice(1)))
    } else if (href.startsWith('stainid-doc:')) {
      event.preventDefault()
      const [target, hash = ''] = href.slice(12).split('#')
      onOpen(Number(target), decodeURIComponent(hash))
    }
  }
  const updated = new Date(doc.modified * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
  return (
    <div className={`report-layout${doc.toc.length >= 3 ? ' with-toc' : ''}`}>
      {doc.toc.length >= 3 && (
        <nav className="report-toc" aria-label="Contents">
          <div className="small secondary report-toc-head">Contents</div>
          {doc.toc.map((h) => (
            <button key={h.id} className={`link-btn report-toc-item level-${h.level}`} onClick={() => jump(h.id)}>{h.text}</button>
          ))}
        </nav>
      )}
      <div>
        <p className="muted small report-meta">
          <code>{doc.path}</code> · updated {updated} · <a href={downloadUrl(doc.path)} download>download</a>
        </p>
        <div ref={body} className="report-body" onClick={click} dangerouslySetInnerHTML={{ __html: doc.html }} />
      </div>
      {zoom && (
        <div className="report-zoom" role="dialog" aria-label={zoom.alt || 'Picture'} onClick={() => setZoom(null)}>
          <img src={zoom.src} alt={zoom.alt} />
          <span className="report-zoom-hint small">Click or press Esc to close</span>
        </div>
      )}
    </div>
  )
}
