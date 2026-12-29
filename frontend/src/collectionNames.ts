// Library IDs and dataset IDs use different names for the same built-ins.
const builtins = [
  { alias: 'fixture', dataset: 'nous-fixture', name: 'Synthetic papers' },
  { alias: 'papers', dataset: 'nous-approved-papers', name: 'Approved papers' },
  { alias: 'scifact', dataset: 'beir-scifact', name: 'BEIR SciFact' },
]

export const collectionNames = new Map(builtins.map(b => [b.alias, b.name]))
export const datasetNames = new Map(builtins.map(b => [b.dataset, b.name]))
