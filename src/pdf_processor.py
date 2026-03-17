"""
PDF text extraction and preprocessing module (with section-aware chunking)
"""
import os
import re
import fitz  # PyMuPDF
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -------- Section-aware helpers --------

HEADER_PATTERNS = [
    r'^(#{1,6})\s+.+$',             # Markdown headers (#, ##, ### ...)
    r'^.+\n[=\-]{2,}\s*$',          # Underlined headers (Setext)
    r'^[A-Z][A-Z0-9 \-:]{3,}$'      # ALL CAPS style headings (heuristic)
]

def is_header_line(line: str) -> bool:
    for pat in HEADER_PATTERNS:
        if re.match(pat, line.strip(), re.MULTILINE):
            return True
    return False

def split_by_headers_keep_sections(text: str, max_section_chars: int = 1800) -> List[str]:
    """
    Section-aware splitter:
    - Splits on header lines.
    - Keeps each header with its following content.
    - If a section exceeds max_section_chars, soft-split it on paragraph boundaries.
    """
    lines = text.split('\n')
    chunks: List[str] = []
    current: List[str] = []

    def flush_current():
        if current:
            chunk_text = '\n'.join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

    for line in lines:
        if is_header_line(line):
            flush_current()
            current = [line]
        else:
            current.append(line)
    flush_current()

    # Soft-split sections that are too large
    final_chunks: List[str] = []
    for sec in chunks:
        if len(sec) <= max_section_chars:
            final_chunks.append(sec)
        else:
            parts = re.split(r'\n\s*\n', sec)  # paragraph-level splits
            buf: List[str] = []
            size = 0
            for p in parts:
                if size + len(p) + 2 > max_section_chars and buf:
                    final_chunks.append('\n\n'.join(buf).strip())
                    buf, size = [], 0
                buf.append(p)
                size += len(p) + 2
            if buf:
                final_chunks.append('\n\n'.join(buf).strip())
    return final_chunks

def pdf_to_markdown_with_headers(pdf_path: str, max_levels: int = 3) -> str:
    """
    Heuristic: use font sizes to mark headers, then build a markdown-like text.
    Larger font sizes → higher-level headers (#, ##, ###).
    """
    doc = fitz.open(pdf_path)
    sizes = set()
    pages_dict = []
    for page in doc:
        d = page.get_text("dict")
        pages_dict.append(d)
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    sizes.add(round(s.get("size", 0), 1))
    if not sizes:
        # Fallback to raw text if no sizes collected
        return "\n".join([page.get_text() for page in doc])

    sizes_sorted = sorted(list(sizes), reverse=True)
    header_map = {}
    for idx, fs in enumerate(sizes_sorted[:max_levels], start=1):
        header_map[fs] = "#" * idx + " "
    body_limit = min(header_map.keys()) - 0.1 if header_map else 9e9

    md_lines: List[str] = []
    for d in pages_dict:
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                line_parts: List[str] = []
                for s in l.get("spans", []):
                    txt = s.get("text", "").strip()
                    if not txt:
                        continue
                    fs = round(s.get("size", 0), 1)
                    if fs in header_map and fs > body_limit:
                        if line_parts:
                            md_lines.append(" ".join(line_parts))
                            line_parts = []
                        md_lines.append(f"{header_map[fs]}{txt}")
                    else:
                        line_parts.append(txt)
                if line_parts:
                    md_lines.append(" ".join(line_parts))
        md_lines.append("")  # paragraph break
    return "\n".join(md_lines).strip()


class PDFProcessor:
    """Handles PDF text extraction and preprocessing with section-aware chunking"""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        use_section_headers: bool = True,
        use_visual_headers: bool = False,
        max_section_chars: int = 1800
    ):
        """
        use_section_headers: Split on Markdown-like headers in extracted text.
        use_visual_headers: Promote headers via font sizes first, then split (more robust).
        max_section_chars: Soft cap for section size before paragraph-based splitting.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_section_headers = use_section_headers
        self.use_visual_headers = use_visual_headers
        self.max_section_chars = max_section_chars

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from a single PDF file"""
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                text += page_text + "\n"
            doc.close()
            logger.info(f"Successfully extracted text from {pdf_path}")
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {str(e)}")
            raise

    def _section_aware_chunks(self, pdf_path: str, raw_text: Optional[str]) -> List[str]:
        """
        Produce section-aware chunks using either direct header splitting
        or by promoting headers via font sizes first.
        """
        if self.use_visual_headers:
            md = pdf_to_markdown_with_headers(pdf_path, max_levels=3)
            if md and md.count("#") >= 1:
                return split_by_headers_keep_sections(md, max_section_chars=self.max_section_chars)
            # Fallback to raw text if visual headers fail
            logger.warning("Visual header promotion produced no headers; falling back to raw text header split.")
        if raw_text:
            clean = self.clean_text(raw_text)
            return split_by_headers_keep_sections(clean, max_section_chars=self.max_section_chars)
        return []

    def process_pdfs_from_directory(self, directory_path: str) -> List[Dict[str, Any]]:
        """Process all PDFs in a directory and return documents with metadata"""
        documents: List[Dict[str, Any]] = []
        pdf_files = list(Path(directory_path).glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {directory_path}")
            return documents

        for pdf_file in pdf_files:
            try:
                docs = self.process_single_pdf(str(pdf_file))
                documents.extend(docs)
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {str(e)}")
                continue

        logger.info(f"Successfully processed {len(pdf_files)} PDF files into {len(documents)} document chunks")
        return documents

    def split_text_into_chunks(self, text: str) -> List[str]:
        """Split text into overlapping fixed-size chunks (fallback)"""
        if not text:
            return []
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                last_period = text.rfind('.', start + self.chunk_size - 100, end)
                last_newline = text.rfind('\n', start + self.chunk_size - 100, end)
                if last_period > start:
                    end = last_period + 1
                elif last_newline > start:
                    end = last_newline + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap if end - self.chunk_overlap > start else end
        return chunks

    def process_single_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Process a single PDF file and return document chunks"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        documents: List[Dict[str, Any]] = []
        try:
            raw = self.extract_text_from_pdf(pdf_path)

            chunks: List[str] = []
            splitter_used = "fixed"

            # Prefer section-aware splitting if enabled
            if self.use_section_headers or self.use_visual_headers:
                sec_chunks = self._section_aware_chunks(pdf_path, raw)
                if sec_chunks:
                    chunks = sec_chunks
                    splitter_used = "headers"
                else:
                    # Fallback to fixed-size chunking
                    chunks = self.split_text_into_chunks(raw)
                    splitter_used = "fixed"
            else:
                chunks = self.split_text_into_chunks(raw)
                splitter_used = "fixed"

            for i, chunk in enumerate(chunks):
                documents.append({
                    "content": chunk,
                    "metadata": {
                        "source": os.path.basename(pdf_path),
                        "chunk_id": i,
                        "total_chunks": len(chunks),
                        "splitter": splitter_used
                    }
                })
            for i , chunk in enumerate(chunks):
                preview = chunk[:200].replace("\n"," ")
                logger.info(f"[chunk {i+1}/{len(chunks)}]  {preview}....")
         

            logger.info(f"Processed {pdf_path} into {len(chunks)} chunks via '{splitter_used}' splitter")

        except Exception as e:
            logger.error(f"Failed to process {pdf_path}: {str(e)}")
            raise

        return documents

    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        # Preserve newlines to help header detection; normalize spaces otherwise
        text = text.replace('\x0c', ' ')  # Form feed
        text = text.replace('\xa0', ' ')  # Non-breaking space
        # Avoid collapsing all whitespace into single spaces; keep newlines
        text = re.sub(r'[ \t]+', ' ', text)
        # Normalize multiple blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()


if __name__ == "__main__":
    # Test the PDF processor
    processor = PDFProcessor(
        chunk_size=750,
        chunk_overlap=150,
        use_section_headers=True,   # split on '## ...' headers in text
        use_visual_headers=False,   # set True if PDF lacks textual headers
        max_section_chars=1800
    )

    # Create test directory if it doesn't exist
    test_dir = "./data/pdfs"
    os.makedirs(test_dir, exist_ok=True)

    print("PDF Processor initialized successfully!")
    print(f"Chunk size: {processor.chunk_size}")
    print(f"Chunk overlap: {processor.chunk_overlap}")
    print(f"Section headers: {processor.use_section_headers}")
    print(f"Visual headers: {processor.use_visual_headers}")
    print(f"Max section chars: {processor.max_section_chars}")
    print(f"Ready to process PDFs from: {test_dir}")
