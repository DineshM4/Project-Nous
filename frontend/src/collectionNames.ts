// Library IDs and dataset IDs use different names for the same built-ins.
const builtins = [
  { alias: 'fixture', dataset: 'nous-fixture', name: 'Demo papers' },
  { alias: 'papers', dataset: 'nous-full-papers', name: 'AI research papers' },
  { alias: 'scifact', dataset: 'beir-scifact', name: 'Science abstracts' },
]

export const collectionNames = new Map(builtins.map(b => [b.alias, b.name]))
export const datasetNames = new Map(builtins.map(b => [b.dataset, b.name]))

export function paperTitle(id: string, title: string) {
  if (id === 'synthetic-alpha-v1') return 'Alpha · Demo paper'
  if (id === 'synthetic-beta-v1') return 'Beta · Demo paper'
  if (id === 'nous-synthetic-retrieval-v1') return 'Search basics · Demo paper'
  return title
}
