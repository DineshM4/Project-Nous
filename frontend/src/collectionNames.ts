// Library IDs and dataset IDs use different names for the same built-ins.
const builtins = [
  { alias: 'fixture', dataset: 'nous-fixture', name: 'Demo papers',
    about: 'Three short, fictional PDFs for practice. Alpha and Beta are made-up search methods.' },
  { alias: 'papers', dataset: 'nous-approved-papers', name: 'AI research papers',
    about: 'Search selected passages from eight AI research papers. Open a match to read the full PDF.' },
  { alias: 'scifact', dataset: 'beir-scifact', name: 'Science abstracts',
    about: 'Search titles and abstracts from SciFact. This collection has no full PDFs.' },
]

export const collectionNames = new Map(builtins.map(b => [b.alias, b.name]))
export const datasetNames = new Map(builtins.map(b => [b.dataset, b.name]))
export const descriptions = new Map(builtins.map(b => [b.alias, b.about]))

export function paperTitle(id: string, title: string) {
  if (id === 'synthetic-alpha-v1') return 'Alpha · Demo paper'
  if (id === 'synthetic-beta-v1') return 'Beta · Demo paper'
  if (id === 'nous-synthetic-retrieval-v1') return 'Search basics · Demo paper'
  return title
}
