const paths = {
  layers: 'M1.5 9 12 4l10.5 5L12 14zM6 12l-4.5 2.5L12 20l10.5-5.5L18 12',
  search: 'M17 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0ZM15 15.5l6.5 6.5',
  book: 'M12 6Q8 2 1.5 4.5v15Q7 17 12 21q5-4 10.5-1.5v-15Q16 2 12 6v15',
  dictionary: 'M5 21a2.5 2.5 0 0 1 0-5h15V2H5a2.5 2.5 0 0 0-2.5 2.5v14M5 21h15m-1.5-5v5M7 12l2.5-7 2.5 7m-4-2h3m4-4h2m-2 3h2m-2 3h2',
  nodes: 'M15 5a3 3 0 1 0-6 0 3 3 0 1 0 6 0ZM7 18a3 3 0 1 0-6 0 3 3 0 1 0 6 0Zm16 0a3 3 0 1 0-6 0 3 3 0 1 0 6 0ZM5.5 15.5l5-8m3 0 5 8',
  folder: 'M3 4h6l2.5 3H21q1 0 1 1v11q0 1-1 1H3q-1 0-1-1V5q0-1 1-1Z',
  file: 'M4 2h10l6 6v13q0 1-1 1H5q-1 0-1-1zM14 2v6h6M8 13h7m-7 4h7',
  down: 'M5 9l7 7 7-7',
  arrow: 'M3 12h17m-7-7 7 7-7 7',
  open: 'M5 19 19 5M6 5h13v13',
  settings: 'M2 5h12m4 0h4M2 12h4m4 0h12M2 19h10m4 0h6M18 5a2 2 0 1 0-4 0 2 2 0 1 0 4 0ZM10 12a2 2 0 1 0-4 0 2 2 0 1 0 4 0Zm6 7a2 2 0 1 0-4 0 2 2 0 1 0 4 0Z',
  add: 'M3 12h18M12 3v18',
  refresh: 'M21 4v5h-5M3 20v-5h5M4 10a9 9 0 0 1 17-1m-1 5a9 9 0 0 1-17 1',
  lock: 'M7 10V8a5 5 0 0 1 10 0v2M6 10h12q2 0 2 2v8q0 2-2 2H6q-2 0-2-2v-8q0-2 2-2Z',
  pdf: 'M4 1h10l7 7v13q0 2-2 2H4q-2 0-2-2V3q0-2 2-2ZM14 1v7h7',
}

export function Icon({ name }: { name: keyof typeof paths }) {
  return <svg className={'icon ' + name} viewBox="0 0 24 24" aria-hidden="true" fill="none"
    stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
    {name === 'pdf' && <text x="5" y="19" fill="currentColor" stroke="none" fontSize="6" fontWeight="700">PDF</text>}
  </svg>
}
