import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import type { TableInfo } from '../api'
import { downloadUrl } from '../api'
import { Empty, HelpBox, PageHead, Term } from '../components'
import { useStored } from '../hooks'
import { DataTable } from '../measures/DataTable'
import { Downloads } from '../measures/Downloads'
import { MeasureGuide } from '../measures/MeasureGuide'
import { MeasurePicker } from '../measures/MeasurePicker'
import { MeasureView } from '../measures/MeasureView'
import type { TableColumns } from '../measures/data'
import { ResultsCache, mainTables, tableUrl, useShared } from '../measures/data'
import { Choice, Waiting } from '../measures/parts'
import type { ReportDoc } from '../measures/Report'
import { ReportTab, reportTabs } from '../measures/Report'
import type { MeasureFilter, TableStats } from '../measures/stats'
import { DEFAULT_FILTER } from '../measures/stats'

const TABS: [string, string][] = [['plot', 'Plot by group'], ['numbers', 'Table of numbers'], ['guide', 'What the measures mean'], ['downloads', 'Downloads']]

export default function Results() {
  return <ResultsCache><ResultsPage /></ResultsCache>
}

function ResultsPage() {
  const tables = useShared<TableInfo[]>('/api/tables')
  const { donorRegion: DONOR_REGION_TABLE } = mainTables((tables.data ?? []).map((t) => t.name))
  const main = tables.data?.find((t) => t.name === DONOR_REGION_TABLE)
  return (
    <>
      <PageHead title="Results" subtitle="Every measure of your study by diagnosis group and brain region, what it means, and the tables to download.">
        {main && <a className="btn primary" href={downloadUrl(main.path)} download>Download results table</a>}
      </PageHead>
      <HelpBox id="results">
        <ul>
          <li>Pick a measure on the left to see it plotted by diagnosis group, with a summary per group and the value of every <Term>donor-region</Term> below.</li>
          <li>Counts and areas are pooled over all fields and replicate cores before dividing, so every <Term>density</Term> is per mm² of usable tissue.</li>
          <li>The plots show raw values, for looking at the data. Below each plot are the tests of the differences between groups, with what
            they were adjusted for: the study's own analysis where the project has it, otherwise a quick test.</li>
          <li><b>Replicate agreement (ICC)</b> next to a measure: many donors have two cores from the same brain region, and this says how close the
            measure's values on those two cores are (1 = the same, 0 = no closer than two different donors; good from 0.75, weak below 0.5). A weak
            measure is still shown: one core says less about its donor-region, so read its group differences with care. “not measured” means there were
            too few pairs of cores to tell.</li>
          <li>Every measure is listed. “Significant only” and “Only show reliable measures” above the list narrow it, only while they are switched on,
            to the measures that differ between two groups or whose two cores agree well enough (the level is under Test options).</li>
          <li>Tabs after Downloads, if the project has any, are its written reports (listed under <code>results.documents</code> in the project's
            stainid.yaml): what the study found, in words, with its figures.</li>
        </ul>
      </HelpBox>
      <Waiting state={tables} label="Looking for results tables…">
        {(list) => list.some((t) => t.main) ? <ResultsBody tables={list} /> : (
          <Empty>
            <p style={{ marginTop: 0 }}>No results yet. They appear here once the run has made the results tables (its last step).</p>
            <Link className="btn primary" to="/workflow#v2_measures">Go to Run</Link>
          </Empty>
        )}
      </Waiting>
    </>
  )
}

function ResultsBody({ tables }: { tables: TableInfo[] }) {
  const { donorRegion: DONOR_REGION_TABLE, core: CORE_TABLE } = mainTables(tables.map((t) => t.name))
  const [stored, setTable] = useStored('stainid.results.table', DONOR_REGION_TABLE)
  const [storedTab, setTab] = useStored<string>('stainid.results.tab', 'plot')
  const reports = useShared<ReportDoc[]>('/api/results/documents')
  const docs = reports.data ?? []
  const docTabs = reportTabs(docs)
  const [chosenDocs, setChosenDocs] = useStored<Record<string, number>>('stainid.results.documents', {})
  const [anchor, setAnchor] = useState('')
  const builtIn = TABS.some(([key]) => key === storedTab)
  const tab = builtIn || (storedTab.startsWith('doc:') && (docTabs.includes(storedTab.slice(4)) || !reports.data)) ? storedTab : 'plot'
  const reportTab = tab.startsWith('doc:') ? tab.slice(4) : null
  const openDoc = (id: number, at = '') => {
    const doc = docs.find((d) => d.id === id)
    if (!doc) return
    setChosenDocs({ ...chosenDocs, [doc.tab]: id })
    setTab(`doc:${doc.tab}`)
    setAnchor(at)
  }
  const [measure, setMeasure] = useStored('stainid.results.measure', '')
  const fallback = tables.find((t) => t.name === DONOR_REGION_TABLE) ?? tables.find((t) => t.main)!
  const table = tables.find((t) => t.name === stored) ?? fallback
  const info = useShared<TableColumns>(tableUrl(table.name, 'columns'))
  const level = table.name === CORE_TABLE ? CORE_TABLE : DONOR_REGION_TABLE
  const levels: [string, string][] = [[DONOR_REGION_TABLE, 'Donor-region'], ...(tables.some((t) => t.name === CORE_TABLE) ? [[CORE_TABLE, 'Core'] as [string, string]] : [])]
  const open = (name: string) => { setTable(name); setTab('plot') }

  return (
    <div className="card results-card">
      {!reportTab && <div className="row results-top">
        {table.name === DONOR_REGION_TABLE || table.name === CORE_TABLE ? (
          <>
            <span className="small secondary">One value per</span>
            <Choice label="One value per" value={level} options={levels} onChange={setTable} />
            <span className="muted small">{table.name === CORE_TABLE ? 'Each core on its own.' : 'Replicate cores of a donor and region pooled.'}</span>
          </>
        ) : (
          <>
            <span className="small">Showing <b>{table.main ? table.title : table.name}</b></span>
            <button className="link-btn small" onClick={() => setTable(DONOR_REGION_TABLE)}>Back to the main results</button>
          </>
        )}
      </div>}
      <div className="tabs" role="tablist">
        {[...TABS, ...docTabs.map((name) => [`doc:${name}`, name] as [string, string])].map(([key, text]) => (
          <button key={key} role="tab" aria-selected={tab === key} className={`tab${tab === key ? ' active' : ''}${key.startsWith('doc:') ? ' report-tab' : ''}`}
            onClick={() => { setTab(key); setAnchor('') }}>{text}</button>
        ))}
      </div>
      {reportTab ? (
        <Waiting state={reports} label="Looking for reports…">
          {(list) => {
            const here = list.filter((d) => d.tab === reportTab)
            if (!here.length) return null
            return <ReportTab docs={here} chosen={chosenDocs[reportTab] ?? here[0].id} onChoose={(id) => openDoc(id)} onOpen={openDoc} anchor={anchor} />
          }}
        </Waiting>
      ) : tab === 'downloads' ? <Downloads tables={tables} current={table.name} onOpen={open} /> : (
        <Waiting state={info} label="Reading the table…">
          {(columns) => {
            if (tab === 'numbers') return <DataTable table={table.name} info={columns} plain={!table.main} />
            if (tab === 'guide') return <MeasureGuide info={columns} onPick={(c) => { setMeasure(c); setTab('plot') }} />
            return <Explore table={table.name} info={columns} measure={measure} onMeasure={setMeasure} onTable={() => setTab('numbers')} />
          }}
        </Waiting>
      )}
    </div>
  )
}

function Explore({ table, info, measure, onMeasure, onTable }: {
  table: string; info: TableColumns; measure: string; onMeasure: (column: string) => void; onTable: () => void
}) {
  if (!info.groupable.includes('disease_group') || !info.measures.length) {
    return (
      <Empty>
        <p style={{ marginTop: 0 }}>This table has {info.measures.length ? 'no diagnosis group column' : 'no measures'}, so it cannot be plotted by group.</p>
        <button className="btn" onClick={onTable}>See its numbers</button>
      </Empty>
    )
  }
  const chosen = info.measures.find((m) => m.column === measure) ?? info.measures.find((m) => m.key) ?? info.measures[0]
  const stats = useShared<TableStats>(tableUrl(table, 'stats'))
  const [stored, setFilter] = useStored<MeasureFilter>('stainid.results.filter', DEFAULT_FILTER)
  const filter = useMemo(() => ({ ...DEFAULT_FILTER, ...stored }), [stored])
  return (
    <div className="explore">
      <MeasurePicker measures={info.measures} topics={info.topics} value={chosen.column} onChange={onMeasure} stats={stats} filter={filter} onFilter={setFilter} />
      <MeasureView key={chosen.column} table={table} info={info} measure={chosen} stats={stats.data} filter={filter} />
    </div>
  )
}
