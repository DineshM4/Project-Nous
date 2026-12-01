"""Development spot checks for Phase 0; not a retrieval benchmark or gold set."""
from pathlib import Path
import argparse
import json
import re
import unicodedata
import pymupdf

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('--runs-root', type=Path, default=Path('/private/tmp'))
cli.add_argument('--repo', type=Path, default=Path.cwd())
cli.add_argument('--output', type=Path, default=Path('/private/tmp/nous-parser-spotchecks.json'))
args = cli.parse_args()
ROOT = args.runs_root

def norm(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text).casefold())

CHECKS = {
    '2112.04426v3': [
        ('opening', 1, 'a frozen Bert retriever'),
        ('timing', 4, 'precompute all approximate nearest neighbours'),
        ('unit', 4, 'We use a length 64'),
        ('evidence_use', 5, 'integrating the retrieved data through a cross-attention mechanism'),
        ('training', 1, 'We typically train Retro from scratch'),
        ('middle', 25, 'B. Details on the retrieval architecture'),
        ('late', 43, 'The Retro[Off] sample quickly diverges two digits'),
    ],
    '2310.11511v1': [
        ('opening', 1, 'reflection tokens'),
        ('timing', 4, 'the model decodes a retrieval token'),
        ('unit', 4, 'Large-scale passage collections'),
        ('evidence_use', 4, 'Self-RAG processes multiple passages in parallel'),
        ('training', 5, 'We train the generator model'),
        ('middle', 17, 'Definitions of reflection tokens'),
        ('late', 29, 'Table 11: Instructions and demonstrations'),
    ],
    '2403.14403v2': [
        ('opening', 1, 'query complexity'),
        ('timing', 5, 'determining the complexity of each query before attempting a solution'),
        ('unit', 4, 'returns documents based on their relevance'),
        ('evidence_use', 4, 'incorporate it into the input of LLMs'),
        ('training', 6, 'query-complexity classifier, we use and train the T5-Large model'),
        ('middle', 8, 'Classifier Performance'),
        ('late', 14, 'A.3 Implementation Details'),
    ],
}

def load(parser, paper):
    if parser == 'docling' and paper == '2112.04426v3':
        paths = [ROOT / f'nous-docling-retro-batch-{a}-{b}-1' for a,b in [(1,10),(11,20),(21,30),(31,40),(41,43)]]
    else:
        paths = [ROOT / f'nous-{parser}-{paper}-full-1']
    blocks = []
    for path in paths:
        for block in json.loads((path / 'blocks.json').read_text()):
            blocks.append({**block, 'run': path.name})
    return blocks, paths


results = []
for parser in ['pymupdf', 'docling']:
    for paper, checks in CHECKS.items():
        blocks, paths = load(parser, paper)
        source = pymupdf.open(args.repo / 'raw/phase0' / (paper + '.pdf'))
        outcomes = []
        for kind, page, phrase in checks:
            candidates = [b for b in blocks if page in b['pages']]
            single = [b for b in candidates if norm(phrase) in norm(b['text'])]
            joined = norm(' '.join(b['text'] for b in candidates))
            source_page = source[page - 1]
            clipped = []
            for block in single:
                if parser == 'pymupdf':
                    rects = [pymupdf.Rect(block['bbox'])]
                else:
                    rects = []
                    for prov in block['provenance']:
                        if prov['page_no'] != page:
                            continue
                        bbox = prov['bbox']
                        if bbox['coord_origin'] == 'BOTTOMLEFT':
                            rects.append(pymupdf.Rect(bbox['l'], source_page.rect.height - bbox['t'], bbox['r'], source_page.rect.height - bbox['b']))
                        else:
                            rects.append(pymupdf.Rect(bbox['l'], bbox['t'], bbox['r'], bbox['b']))
                for rect in rects:
                    clipped.append(source_page.get_text(clip=rect + (-1,-1,1,1)))
            outcomes.append({'kind': kind, 'pdf_page': page, 'phrase': phrase, 'found_on_expected_page': norm(phrase) in joined, 'phrase_exists_in_source_page': norm(phrase) in norm(source_page.get_text()), 'phrase_exists_in_reported_source_bbox': any(norm(phrase) in norm(t) for t in clipped), 'single_block_matches': [{'run': b['run'], 'ordinal': b['ordinal'], 'pages': b['pages']} for b in single]})
        source_pages = 43 if paper == '2112.04426v3' else (30 if paper == '2310.11511v1' else 15)
        all_pages = sorted({p for b in blocks for p in b['pages']})
        invalid = [b['ordinal'] for b in blocks if not b['pages'] or any(not 1 <= p <= source_pages for p in b['pages'])]
        outcomes_summary = {'parser': parser, 'paper': paper, 'checks': outcomes, 'matched': sum(c['found_on_expected_page'] for c in outcomes), 'total': len(outcomes), 'all_expected_pages_present': all_pages == list(range(1, source_pages + 1)), 'invalid_page_records': invalid, 'section_header_count': sum(b['label'] == 'section_header' for b in blocks), 'multi_page_blocks': sum(len(b['pages']) > 1 for b in blocks)}
        results.append(outcomes_summary)
        print(parser, paper, outcomes_summary['matched'], '/', len(outcomes), 'all pages',outcomes_summary['all_expected_pages_present'],'invalid page records',len(invalid))
        for c in outcomes:
            if not c['found_on_expected_page']: print('MISSING',c['kind'],c['phrase'])
            if not c['phrase_exists_in_reported_source_bbox']: print('BBOX CHECK FAILED',c['kind'],c['phrase'])

continuity=[]
for parser in ['pymupdf','docling']:
    blocks,_=load(parser,'2403.14403v2')
    for page,phrase in [(8,'utilizing inductive bias in datasets'),(14,'Self-RAG. This baseline (Asai et al., 2024) trains the LLM')]:
        text=' '.join(b['text'] for b in blocks if page in b['pages'])
        continuity.append({'parser':parser,'paper':'2403.14403v2','pdf_page':page,'phrase':phrase,'contiguous_in_page_output':norm(phrase) in norm(text)})
report={'purpose':'21 development text-location spot checks per parser. Presence is not semantic support or full extraction fidelity. Source bounding-box checks cover only these selected phrases.', 'normalization':'NFKC + casefold + removal of punctuation and whitespace for diagnostics only. Not canonical-text normalization.', 'bbox_check':'Convert bottom-left coordinates when needed, expand each reported bbox by one PDF point, and check the selected phrase against text clipped from the original PDF.', 'results':results,'paragraph_continuity_diagnostics':continuity}
path=args.output; path.write_text(json.dumps(report,indent=2)+'\n')
print(path)
failed=[r for r in results if not r['all_expected_pages_present'] or r['invalid_page_records'] or any(not all(c[k] for k in ['found_on_expected_page','phrase_exists_in_source_page','phrase_exists_in_reported_source_bbox']) for c in r['checks'])]
raise SystemExit(bool(failed))
