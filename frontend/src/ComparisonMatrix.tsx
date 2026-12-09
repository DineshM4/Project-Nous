import { useEffect, useRef, useState } from 'react'
import { dimensionIds, dimensions, type Matrix, type Paper } from './api'

type SupportedCell = Extract<Matrix['cells'][number], { status: 'supported' }>

export function paperTitle(paper: Paper) {
  return paper.title.replace(/ \(synthetic fixture, v1\)$/, '')
}

function EvidencePanel({ cell, paper, records, onClose }: {
  cell: SupportedCell; paper: Paper; records: Matrix['evidence']; onClose: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { dialog.current?.showModal() }, [])

  function close() {
    dialog.current?.close()
    onClose()
  }

  return <dialog ref={dialog} className="evidence-panel" aria-labelledby="evidence-title" onCancel={event => {
    event.preventDefault()
    close()
  }}>
    <div className="panel-heading">
      <h2 id="evidence-title">Claim evidence</h2>
      <button type="button" onClick={close}>Close</button>
    </div>
    <p className="paper-version">{paperTitle(paper)} <small>{paper.paper_version_id}</small></p>
    <h3>{dimensions[cell.dimension_id][0]}</h3>
    <p>{cell.claim}</p>
    {records.map(record => <section className="passage" key={record.block_id}>
      <h3>Source excerpt · PDF page {record.locator.value}</h3>
      <blockquote>{record.excerpt}</blockquote>
      <a href={'/' + record.source_link} target="_blank" rel="noreferrer">Open PDF at page {record.locator.value}
        <span className="sr-only"> (opens in a new tab)</span>
      </a>
    </section>)}
  </dialog>
}

export function ComparisonMatrix({ matrix, papers }: { matrix: Matrix; papers: Paper[] }) {
  const [inspected, setInspected] = useState<SupportedCell | null>(null)
  const opener = useRef<HTMLButtonElement | null>(null)
  const evidence = new Map(matrix.evidence.map(record => [record.block_id, record]))
  const cells = new Map(matrix.cells.map(cell => [cell.cell_id, cell]))
  const paperById = new Map(papers.map(p => [p.paper_version_id, p]))

  return <>
    <div className="table-scroll" role="region" aria-label="Comparison matrix" tabIndex={0}>
      <table>
        <caption className="sr-only">Retrieval methods by dimension and selected paper</caption>
        <thead><tr><th scope="col">Dimension</th>{papers.map(p =>
          <th scope="col" key={p.paper_version_id}>{paperTitle(p)}</th>)}</tr></thead>
        <tbody>{dimensionIds.map(dim => <tr key={dim}>
          <th scope="row">{dimensions[dim][0]}</th>
          {papers.map(p => {
            const cell = matrix.cells.find(c => c.dimension_id === dim && c.paper_version_id === p.paper_version_id)!
            return <td key={p.paper_version_id}>{cell.status === 'supported' ?
              <button className="claim" id={'claim-' + cell.cell_id} aria-haspopup="dialog" onClick={event => {
                opener.current = event.currentTarget
                setInspected(cell)
              }}>{cell.claim}</button> :
              <><strong className="missing">Insufficient evidence</strong>{cell.reason}</>}</td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
    {!!matrix.synthesis?.length && <section className="synthesis" aria-labelledby="synthesis-title">
      <h2 id="synthesis-title">Synthesis</h2>
      {matrix.synthesis.map((statement, index) => <div key={index}>
        <p>{statement.claim}</p>
        <ul aria-label="Supporting cells">{[...new Set(statement.cell_ids)].map(id => {
          const cell = cells.get(id)!
          return <li key={id}><a href={'#claim-' + encodeURIComponent(id)}>
            {paperTitle(paperById.get(cell.paper_version_id)!)} · {dimensions[cell.dimension_id][0]}
          </a></li>
        })}</ul>
      </div>)}
    </section>}
    {inspected && <EvidencePanel cell={inspected} paper={paperById.get(inspected.paper_version_id)!}
      records={[...new Set(inspected.evidence_ids)].map(id => evidence.get(id)!)} onClose={() => {
        setInspected(null)
        opener.current?.focus()
      }} />}
  </>
}
