"""
Data Processing Pipeline
========================
Handles PDF text extraction, cleaning, and preparation for training.
Includes Google Drive download integration.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ============================================================================
# Google Drive Downloader
# ============================================================================
class GDriveDownloader:
    """Download PDF materials from Google Drive."""

    def __init__(self, folder_id: str, output_dir: Path):
        self.folder_id = folder_id
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download(self) -> List[Path]:
        """Download all files from the Google Drive folder."""
        try:
            import gdown
        except ImportError:
            raise ImportError("Install gdown: pip install gdown")

        logger.info(f"[DOWNLOAD] Downloading from Google Drive folder: {self.folder_id}")
        logger.info(f"   Output directory: {self.output_dir}")

        url = f"https://drive.google.com/drive/folders/{self.folder_id}"

        try:
            gdown.download_folder(
                url=url,
                output=str(self.output_dir),
                quiet=False,
                use_cookies=False,
            )
        except Exception as e:
            logger.error(f"gdown folder download failed: {e}")
            logger.warning(f"[WARN] Failed to download folder. Trying individual file download...")
            self._download_individual(url)

        # Return list of downloaded PDFs
        pdfs = list(self.output_dir.rglob("*.pdf"))
        logger.info(f"[OK] Downloaded {len(pdfs)} PDF files")
        return pdfs

    def _download_individual(self, url: str):
        """Fallback: try to list and download files individually."""
        import gdown
        try:
            # Try to get file list
            gdown.download_folder(
                url=url,
                output=str(self.output_dir),
                quiet=False,
                use_cookies=False,
                remaining_ok=True,
            )
        except Exception as e:
            logger.error(f"Individual download also failed: {e}")
            logger.error(f"[ERROR] Could not download from Drive. Please manually copy PDFs to:")
            logger.error(f"   {self.output_dir}")


# ============================================================================
# PDF Text Extractor
# ============================================================================
class PDFExtractor:
    """Extract text from PDF files using PyMuPDF with pypdf fallback."""

    def __init__(self):
        self._check_dependencies()

    def _check_dependencies(self):
        """Verify PDF libraries are available."""
        self.has_fitz = False
        self.has_pypdf = False
        try:
            import fitz  # PyMuPDF
            self.has_fitz = True
        except ImportError:
            pass
        try:
            import pypdf
            self.has_pypdf = True
        except ImportError:
            pass

        if not self.has_fitz and not self.has_pypdf:
            raise ImportError(
                "No PDF library found. Install PyMuPDF: pip install PyMuPDF"
            )

    def extract(self, pdf_path: Path) -> Dict:
        """Extract text and metadata from a PDF file.
        
        Returns:
            Dict with keys: 'filename', 'pages', 'total_pages', 'full_text', 'metadata'
        """
        if self.has_fitz:
            return self._extract_fitz(pdf_path)
        else:
            return self._extract_pypdf(pdf_path)

    def _extract_fitz(self, pdf_path: Path) -> Dict:
        """Extract text using PyMuPDF (fitz) — primary method."""
        import fitz

        doc = fitz.open(str(pdf_path))
        pages = []
        full_text_parts = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            pages.append({
                "page_num": page_num + 1,
                "text": text,
                "char_count": len(text),
            })
            full_text_parts.append(text)

        metadata = {
            "title": doc.metadata.get("title", ""),
            "author": doc.metadata.get("author", ""),
            "subject": doc.metadata.get("subject", ""),
            "page_count": len(doc),
        }
        doc.close()

        return {
            "filename": pdf_path.name,
            "filepath": str(pdf_path),
            "pages": pages,
            "total_pages": len(pages),
            "full_text": "\n\n".join(full_text_parts),
            "metadata": metadata,
        }

    def _extract_pypdf(self, pdf_path: Path) -> Dict:
        """Extract text using pypdf — fallback method."""
        import pypdf

        reader = pypdf.PdfReader(str(pdf_path))
        pages = []
        full_text_parts = []

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({
                "page_num": page_num + 1,
                "text": text,
                "char_count": len(text),
            })
            full_text_parts.append(text)

        metadata = {
            "title": reader.metadata.get("/Title", "") if reader.metadata else "",
            "author": reader.metadata.get("/Author", "") if reader.metadata else "",
            "page_count": len(reader.pages),
        }

        return {
            "filename": pdf_path.name,
            "filepath": str(pdf_path),
            "pages": pages,
            "total_pages": len(pages),
            "full_text": "\n\n".join(full_text_parts),
            "metadata": metadata,
        }


# ============================================================================
# Text Cleaner
# ============================================================================
class TextCleaner:
    """Clean and normalize extracted text."""

    def __init__(
        self,
        min_line_length: int = 10,
        remove_page_numbers: bool = True,
        remove_headers_footers: bool = True,
        normalize_whitespace: bool = True,
        fix_encoding: bool = True,
    ):
        self.min_line_length = min_line_length
        self.remove_page_numbers = remove_page_numbers
        self.remove_headers_footers = remove_headers_footers
        self.normalize_whitespace = normalize_whitespace
        self.fix_encoding = fix_encoding

    def clean(self, text: str) -> str:
        """Apply all cleaning steps to text."""
        if not text:
            return ""

        if self.fix_encoding:
            text = self._fix_encoding(text)

        if self.remove_page_numbers:
            text = self._remove_page_numbers(text)

        if self.remove_headers_footers:
            text = self._remove_headers_footers(text)

        if self.normalize_whitespace:
            text = self._normalize_whitespace(text)

        # Filter short lines
        lines = text.split("\n")
        lines = [l for l in lines if len(l.strip()) >= self.min_line_length]
        text = "\n".join(lines)

        return text.strip()

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        replacements = {
            "\u2018": "'", "\u2019": "'",  # Smart quotes
            "\u201c": '"', "\u201d": '"',
            "\u2013": "-", "\u2014": "-",  # Dashes
            "\u2026": "...",               # Ellipsis
            "\ufeff": "",                  # BOM
            "\u00a0": " ",                 # Non-breaking space
            "\uf0b7": "•",                 # Bullet
            "\uf0a7": "§",                 # Section
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def _remove_page_numbers(self, text: str) -> str:
        """Remove standalone page numbers."""
        # Lines that are just a number (possibly with dashes or "Page")
        text = re.sub(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
        return text

    def _remove_headers_footers(self, text: str) -> str:
        """Remove common header/footer patterns."""
        # Remove lines that look like running headers (ALL CAPS short lines)
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            stripped = line.strip()
            # Skip short ALL CAPS lines (likely headers)
            if stripped and len(stripped) < 80 and stripped == stripped.upper() and len(stripped.split()) <= 8:
                # But keep if it looks like a section heading with a number
                if not re.match(r"^\d+[\.\)]\s", stripped):
                    continue
            cleaned.append(line)
        return "\n".join(cleaned)

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace while preserving paragraph breaks."""
        # Replace tabs with spaces
        text = text.replace("\t", " ")
        # Collapse multiple spaces
        text = re.sub(r" {2,}", " ", text)
        # Collapse 3+ newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text


# ============================================================================
# Main Processing Pipeline
# ============================================================================
class DataProcessor:
    """Main pipeline for processing PDFs into training-ready text."""

    def __init__(self, config=None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config.data
        self.extractor = PDFExtractor()
        self.cleaner = TextCleaner(
            min_line_length=self.config.min_line_length,
            remove_page_numbers=self.config.remove_page_numbers,
            remove_headers_footers=self.config.remove_headers_footers,
            normalize_whitespace=self.config.normalize_whitespace,
            fix_encoding=self.config.fix_encoding,
        )

    def download_from_gdrive(self, folder_id: str = None) -> List[Path]:
        """Download PDFs from Google Drive."""
        fid = folder_id or self.config.gdrive_folder_id
        if not fid:
            raise ValueError("No Google Drive folder ID provided")

        downloader = GDriveDownloader(fid, self.config.raw_pdfs_dir)
        return downloader.download()

    def process_all(self, skip_download: bool = False) -> Dict:
        """Process all PDFs in the raw_pdfs directory.
        
        Returns:
            Dict with processing statistics
        """
        # Download from Google Drive if configured
        if not skip_download and self.config.gdrive_folder_id:
            self.download_from_gdrive()

        # Find all PDFs
        pdf_files = list(self.config.raw_pdfs_dir.rglob("*.pdf"))
        if not pdf_files:
            logger.warning(f"[WARN] No PDF files found in {self.config.raw_pdfs_dir}")
            logger.warning(f"  Please copy your PDFs there or set GDRIVE_FOLDER_ID")
            return {"processed": 0, "failed": 0}

        logger.info(f"[FILE] Found {len(pdf_files)} PDF files")

        stats = {
            "processed": 0,
            "failed": 0,
            "total_pages": 0,
            "total_chars": 0,
            "files": [],
        }

        corpus_parts = []

        for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
            try:
                # Extract text
                doc = self.extractor.extract(pdf_path)

                # Clean text
                cleaned_text = self.cleaner.clean(doc["full_text"])

                # Preserve page-level text and provenance for retrieval citations.
                # The combined document text remains useful for training experiments,
                # while this manifest lets the vector store map a retrieved chunk back
                # to the exact page of the original PDF.
                page_records = []
                for page in doc["pages"]:
                    page_text = self.cleaner.clean(page["text"])
                    if page_text:
                        page_records.append({
                            "page_number": page["page_num"],
                            "text": page_text,
                            "char_count": len(page_text),
                        })

                if len(cleaned_text) < 100:
                    logger.warning(f"Skipping {pdf_path.name}: too little text after cleaning")
                    stats["failed"] += 1
                    continue

                # Save individual cleaned text
                output_file = self.config.extracted_text_dir / f"{pdf_path.stem}.txt"
                output_file.write_text(cleaned_text, encoding="utf-8")

                # Save metadata
                meta_file = self.config.extracted_text_dir / f"{pdf_path.stem}.json"
                meta = {
                    "source": pdf_path.name,
                    "pages": doc["total_pages"],
                    "chars_raw": len(doc["full_text"]),
                    "chars_cleaned": len(cleaned_text),
                    "metadata": doc["metadata"],
                }
                meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                # Store the PDF path relative to the configured raw-PDF directory;
                # never persist an absolute local path in retrieval metadata.
                try:
                    pdf_relative_path = str(pdf_path.relative_to(self.config.raw_pdfs_dir))
                except ValueError:
                    pdf_relative_path = pdf_path.name

                page_manifest = {
                    "source": pdf_path.name,
                    "pdf_relative_path": pdf_relative_path,
                    "pages": page_records,
                }
                page_manifest_file = output_file.with_suffix(".pages.json")
                page_manifest_file.write_text(
                    json.dumps(page_manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                corpus_parts.append(cleaned_text)

                stats["processed"] += 1
                stats["total_pages"] += doc["total_pages"]
                stats["total_chars"] += len(cleaned_text)
                stats["files"].append({
                    "name": pdf_path.name,
                    "pages": doc["total_pages"],
                    "chars": len(cleaned_text),
                })

            except Exception as e:
                logger.error(f"Failed to process {pdf_path.name}: {e}")
                stats["failed"] += 1

        # Save combined corpus for training
        if corpus_parts:
            corpus_file = self.config.training_data_dir / "corpus.txt"
            corpus_file.write_text(
                "\n\n".join(corpus_parts), encoding="utf-8"
            )
            logger.info(f"[OK] Saved combined corpus: {corpus_file}")

        # Save stats
        stats_file = self.config.training_data_dir / "processing_stats.json"
        stats_file.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        logger.info(f"\n{'='*50}")
        logger.info(f"Processing Complete:")
        logger.info(f"  [OK] Processed: {stats['processed']} files")
        logger.info(f"  [FAIL] Failed:    {stats['failed']} files")
        logger.info(f"  [PAGES] Pages:    {stats['total_pages']}")
        logger.info(f"  [CHARS] Chars:    {stats['total_chars']:,}")
        logger.info(f"{'='*50}")

        return stats


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process PDF study materials")
    parser.add_argument(
        "--gdrive-id",
        type=str,
        default="11EPaFj5_lZoM_C26nWWu3sbQwUbgYcNK",
        help="Google Drive folder ID to download PDFs from",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Google Drive download (use existing PDFs)",
    )
    parser.add_argument(
        "--pdf-dir",
        type=str,
        help="Custom directory containing PDFs (overrides config)",
    )
    args = parser.parse_args()

    from config import get_config
    config = get_config()

    if args.gdrive_id:
        config.data.gdrive_folder_id = args.gdrive_id
    if args.pdf_dir:
        config.data.raw_pdfs_dir = Path(args.pdf_dir)

    processor = DataProcessor(config)
    processor.process_all(skip_download=args.skip_download)
