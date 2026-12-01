import json
import tarfile
import io
from pathlib import Path
import arxiv
from docling.document_converter import DocumentConverter
import logging
import requests
import time

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def download_file(url: str, dest_path: str, headers: dict = None) -> bool:
    """Downloads a file safely using requests with custom headers."""
    try:
        response = requests.get(url, stream=True, headers=headers, timeout=30)
        response.raise_for_status()
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:  # Filter out keep-alive new chunks
                    f.write(chunk)
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def fetch_raw(arxiv_id: str, client: arxiv.Client, converter: DocumentConverter, dest_dir: str = "raw") -> dict:
    """
    Fetches a paper from arXiv, trying to get LaTeX source first, then falling back to PDF via Docling.
    """
    try:
        search = arxiv.Search(id_list=[arxiv_id])
        result = next(client.results(search), None)
        if result is None:
            logger.error(f"No results found for {arxiv_id}")
            return None
    except Exception as e:
        logger.error(f"Error searching for {arxiv_id}: {e}")
        return None

    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)

    meta = {
        "arxiv_id": arxiv_id,
        "title": result.title,
        "authors": [a.name for a in result.authors],
        "published": result.published.isoformat(),
        "summary": result.summary
    }

    # Custom headers required by arXiv API to prevent rate-limiting/blocks
    headers = {
        "User-Agent": "MyRAGProject/1.0 (dineshkumar.madasamy@gmail.com)"}

    # 1. Try LaTeX source
    try:
        logger.info(f"Downloading source for {arxiv_id}...")
        source_url = f"https://arxiv.org/e-print/{arxiv_id}"
        response = requests.get(source_url, headers=headers, timeout=30)

        if response.status_code == 200:
            # OPTIMIZATION: Collect text fragments in a list instead of string concatenation (+=)
            tex_fragments = []

            try:
                with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
                    tex_members = sorted(
                        [m for m in tar.getmembers() if m.name.endswith('.tex')],
                        key=lambda x: x.name
                    )

                    for member in tex_members:
                        try:
                            f = tar.extractfile(member)
                            if f:
                                tex_fragments.append(
                                    f"\n\n% --- File: {member.name} ---\n\n")
                                tex_fragments.append(
                                    f.read().decode('utf-8', errors='ignore'))
                        except Exception as e:
                            logger.warning(
                                f"Could not read {member.name}: {e}")
            except Exception as e:
                logger.warning(
                    f"Tarfile extraction failed for {arxiv_id}: {e}")

            # Merge the fragments highly efficiently only if we found any text
            if tex_fragments:
                tex_content = "".join(tex_fragments)
                logger.info(f"{arxiv_id}: Fetched via LaTeX")
                return {**meta, "source_type": "latex", "content": tex_content}
        else:
            logger.warning(
                f"Failed to fetch LaTeX for {arxiv_id}. HTTP {response.status_code}")

    except Exception as e:
        logger.warning(f"LaTeX fetch failed for {arxiv_id}: {e}")

    # 2. Fallback to PDF via Docling
    pdf_path = dest_path / f"{arxiv_id}.pdf"
    try:
        logger.info(f"Downloading PDF for {arxiv_id}...")
        if download_file(result.pdf_url, str(pdf_path), headers=headers):
            logger.info(f"{arxiv_id}: Converting PDF via Docling...")
            conv_result = converter.convert(str(pdf_path))
            doc_text = conv_result.document.export_to_markdown()
            return {**meta, "source_type": "docling_pdf", "content": doc_text}
    except Exception as e:
        logger.error(f"PDF fetch/conversion failed for {arxiv_id}: {e}")
        return None
    finally:
        # Clean up the PDF whether conversion succeeded or failed
        if pdf_path.exists():
            pdf_path.unlink()


if __name__ == "__main__":
    PAPER_IDS = [
        "2603.07379",  # existing RAG architecture
        "2507.09477",  # existing RAG architecture
        "2501.09136",   # existing RAG architecture
        "2606.24667",   # RAG embeddings
        "2606.21649",   # RAG embeddings
        "2606.22807",   # Retrieval Improvement
        "2606.18508",   # Retrieval Improvement
        "2409.15127",   # Retrieval Improvement
        "2408.08921",   # GraphRAG
        "2606.18381",   # attention-guided hierarchical RAG framework
        "2604.11419",   # vector RAG, graph RAG, hybrid graph-text RAG, and agentic graph
        "2602.03442",   # hierarchical retrieval interfaces
        "2511.03475",   # RAG Enhancement
        "2504.20734",   # RAG enhancement
        "2602.05975",   # RAG evaluation
        "2409.12941",   # RAG evaluation
        "1706.03762",  # Transformer (Near-miss)
        "1810.04805",  # BERT (Near-miss)
        "2302.13971",  # LLaMA (Near-miss)
        "2201.11903",  # CoT (Near-miss)
        "2203.02155",  # RLHF (Near-miss)
    ]

    Path("raw").mkdir(exist_ok=True)
    results_summary = []

    # Initialize heavy objects ONCE before the loop
    logger.info("Initializing API client and Docling models...")
    global_client = arxiv.Client()
    global_converter = DocumentConverter()

    for pid in PAPER_IDS:
        file_path = Path("raw") / f"{pid}.json"

        # If duplicate then skip the extensive write process
        if file_path.exists():
            logger.info(f"{pid} already exists. Skipping.")
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                results_summary.append(data["source_type"])
            continue

        logger.info(f"Processing {pid}...")
        raw = fetch_raw(pid, global_client, global_converter)

        if raw:
            with file_path.open("w", encoding="utf-8") as f:
                json.dump(raw, f, indent=2)
            results_summary.append(raw["source_type"])
        else:
            logger.error(f"Failed to process {pid}")

        # Sleep to respect arXiv API rate limits
        time.sleep(3)

    latex_count = results_summary.count("latex")
    pdf_count = results_summary.count("docling_pdf")
    logger.info(
        f"Ingestion complete. Total: {len(results_summary)}, LaTeX: {latex_count}, PDF: {pdf_count}")
