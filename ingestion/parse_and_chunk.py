import json
import logging
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter, LatexTextSplitter, MarkdownHeaderTextSplitter

# Configure logging to match your ingestion script
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def chunk_single_paper(json_file_path: Path, output_dir: Path):
    """Reads a raw paper JSON, chunks it hierarchically, and saves to parsed/ dir."""
    with open(json_file_path, "r", encoding="utf-8") as f:
        paper = json.load(f)

    arxiv_id = paper.get("arxiv_id")
    title = paper.get("title")
    content = paper.get("content", "")
    source_type = paper.get("source_type")

    if not content:
        logger.warning(f"No content found for paper {arxiv_id}")
        return

    # 1. Size Definitions
    # Parent chunks provide deep context (approx 3-4 paragraphs)
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200)
    # Child chunks are tightly focused (approx 1 paragraph)
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=50)

    # 2. Document Structural Pre-splitting
    if source_type == "latex":
        # Split clean LaTeX strings smoothly on structural tags
        struct_splitter = LatexTextSplitter(chunk_size=4000, chunk_overlap=400)
        base_sections = struct_splitter.split_text(content)
    elif source_type == "docling_pdf":
        # Split Docling's markdown string output on principal headers
        headers_to_split_on = [("#", "Header 1"), ("##", "Header 2")]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on)
        header_splits = markdown_splitter.split_text(content)
        base_sections = [doc.page_content for doc in header_splits]
    else:
        base_sections = [content]

    hierarchical_chunks = []

    # 3. Build Nested Relationships & Inject Metadata Context
    for p_idx, section_text in enumerate(base_sections):
        parents = parent_splitter.split_text(section_text)

        for p_sub_idx, parent_raw_text in enumerate(parents):
            parent_id = f"{arxiv_id}_P_{p_idx}_{p_sub_idx}"

            # Prepend context directly into the text blocks to boost downstream RAG accuracy
            contextual_parent = f"Paper: {title}\n\n{parent_raw_text}"

            # Sub-slice the parent chunk into small chunks
            children = child_splitter.split_text(parent_raw_text)
            child_blocks = []

            for c_idx, child_raw_text in enumerate(children):
                child_id = f"{parent_id}_C_{c_idx}"
                contextual_child = f"Paper: {title}\n\n{child_raw_text}"

                child_blocks.append({
                    "child_id": child_id,
                    "child_text": contextual_child
                })

            hierarchical_chunks.append({
                "parent_id": parent_id,
                "parent_text": contextual_parent,
                "children": child_blocks
            })

    # 4. Save directly to parsed/{id}.json
    output_file_path = output_dir / f"{arxiv_id}.json"
    with open(output_file_path, "w", encoding="utf-8") as out_f:
        json.dump(hierarchical_chunks, out_f, indent=2)

    logger.info(
        f"Successfully parsed and structured {arxiv_id}.json with {len(hierarchical_chunks)} sections.")


if __name__ == "__main__":
    raw_directory = Path("raw")
    parsed_directory = Path("parsed")

    # Ensure our target folder exists safely
    parsed_directory.mkdir(parents=True, exist_ok=True)

    logger.info("Beginning document chunking loop...")
    raw_files = list(raw_directory.glob("*.json"))

    if not raw_files:
        logger.error(
            "No files found in the 'raw/' folder! Please run your ingestion script first.")
        exit()

    for file_path in raw_files:
        logger.info(f"Processing structure for {file_path.name}...")
        try:
            chunk_single_paper(file_path, parsed_directory)
        except Exception as e:
            logger.error(
                f"Failed to process chunk structure for {file_path.name}: {e}")

    logger.info(
        "All documents successfully processed and saved into 'parsed/' directory!")
