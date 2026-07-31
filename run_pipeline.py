"""
Pipeline Orchestrator
=====================
Master script that runs the pipeline from PDFs to interactive Q&A.
Steps: Download → Extract → Index → Launch
"""

import sys
import time
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print a fancy banner."""
    banner = """
+==============================================================+
|                                                              |
|    RAG Study Assistant for College Studies                   |
|                                                              |
|    Pipeline: PDF -> Text -> Index -> Q&A                     |
|                                                              |
+==============================================================+
    """
    print(banner)


def step_1_download(config, args):
    """Step 1: Download PDFs from Google Drive."""
    print("\n" + "=" * 60)
    print("[DOWNLOAD] STEP 1: Download PDFs from Google Drive")
    print("=" * 60)

    if args.skip_download:
        print("[SKIP] Skipping download (--skip-download flag set)")
        return True

    from data_processing import DataProcessor
    processor = DataProcessor(config)

    gdrive_id = args.gdrive_id or config.data.gdrive_folder_id
    if not gdrive_id:
        print("[WARN] No Google Drive folder ID provided.")
        print(f"  Please copy PDFs manually to: {config.data.raw_pdfs_dir}")

        # Check if PDFs exist
        pdfs = list(config.data.raw_pdfs_dir.rglob("*.pdf"))
        if pdfs:
            print(f"  [OK] Found {len(pdfs)} existing PDFs")
            return True
        else:
            print("  [FAIL] No PDFs found. Cannot continue.")
            return False

    try:
        processor.download_from_gdrive(gdrive_id)
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        pdfs = list(config.data.raw_pdfs_dir.rglob("*.pdf"))
        if pdfs:
            print(f"  [OK] Found {len(pdfs)} existing PDFs, continuing...")
            return True
        return False


def step_2_process(config, args):
    """Step 2: Extract and clean text from PDFs."""
    print("\n" + "=" * 60)
    print("[STEP] STEP 2: Extract and Clean Text from PDFs")
    print("=" * 60)

    from data_processing import DataProcessor
    processor = DataProcessor(config)
    stats = processor.process_all(skip_download=True)

    if stats["processed"] == 0:
        print("[FAIL] No PDFs were processed successfully")
        return False

    return True


def step_3_index(config, args):
    """Step 3: Build vector store index."""
    print("\n" + "=" * 60)
    print("[STEP] STEP 3: Build Vector Store Index")
    print("=" * 60)

    from vector_store import VectorStore
    store = VectorStore(config=config)

    # Clear existing if rebuilding
    if args.rebuild_index:
        store.clear()

    count = store.add_from_extracted()

    if count == 0:
        print("[WARN] No documents added to vector store")
        return False

    stats = store.stats()
    print(f"[STATS] Vector Store: {stats['total_documents']} documents indexed")
    return True


def step_4_launch(config, args):
    """Step 4: Launch the interface."""
    print("\n" + "=" * 60)
    print("🚀 STEP 4: Launch Interface")
    print("=" * 60)

    if args.interface == "cli":
        from cli import create_cli
        create_cli()
    elif args.interface == "web":
        from app import launch
        launch(share=args.share, port=args.port)
    elif args.interface == "both":
        print("Starting web UI (CLI available via cli.py)")
        from app import launch
        launch(share=args.share, port=args.port)
    else:
        print("✓ Pipeline complete! Launch with:")
        print(f"  CLI: python cli.py")
        print(f"  Web: python app.py")


def run_test_mode(config):
    """Quick test with minimal operations."""
    print("\n[TEST] Running in test mode...")

    # Test imports
    modules = [
        ("config", "Config"),
        ("data_processing", "DataProcessor"),
        ("embedding_model", "EmbeddingModel"),
        ("vector_store", "VectorStore"),
        ("retrieval", "Retriever"),
        ("rag_pipeline", "RAGService"),
        ("inference", "InferenceEngine"),
    ]

    for module_name, class_name in modules:
        try:
            module = __import__(module_name)
            cls = getattr(module, class_name)
            print(f"  [OK] {module_name}.{class_name}")
        except Exception as e:
            print(f"  [FAIL] {module_name}.{class_name}: {e}")

    print("\n[OK] Test complete!")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Study Assistant Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run the full pipeline
  python run_pipeline.py --gdrive-id YOUR_FOLDER_ID

  # Skip download, just process existing PDFs
  python run_pipeline.py --skip-download

  # Only build index and launch
  python run_pipeline.py --start-step 3 --skip-download

  # Test mode - verify all imports
  python run_pipeline.py --test-mode
        """,
    )

    parser.add_argument(
        "--gdrive-id",
        type=str,
        default="11EPaFj5_lZoM_C26nWWu3sbQwUbgYcNK",
        help="Google Drive folder ID",
    )
    parser.add_argument("--skip-download", action="store_true", help="Skip PDF download")
    parser.add_argument(
        "--start-step",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Start from this step (default: 1)",
    )
    parser.add_argument(
        "--end-step",
        type=int,
        default=4,
        choices=[1, 2, 3, 4],
        help="End at this step (default: 4)",
    )
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index")
    parser.add_argument(
        "--interface",
        choices=["cli", "web", "both", "none"],
        default="none",
        help="Interface to launch after pipeline",
    )
    parser.add_argument("--port", type=int, default=7860, help="Web UI port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    parser.add_argument("--test-mode", action="store_true", help="Run import tests only")

    args = parser.parse_args()

    print_banner()

    from config import get_config
    config = get_config()

    if args.gdrive_id:
        config.data.gdrive_folder_id = args.gdrive_id

    if args.test_mode:
        run_test_mode(config)
        return

    # Define pipeline steps
    steps = {
        1: ("Download PDFs", step_1_download),
        2: ("Process PDFs", step_2_process),
        3: ("Build Index", step_3_index),
        4: ("Launch Interface", step_4_launch),
    }

    start_time = time.time()

    for step_num in range(args.start_step, args.end_step + 1):
        step_name, step_fn = steps[step_num]

        try:
            success = step_fn(config, args)
            if success is False:
                print(f"\n[FAIL] Step {step_num} ({step_name}) failed!")
                if step_num < 4:  # Critical steps: download, process, index
                    print("Pipeline halted. Fix the issue and retry.")
                    sys.exit(1)
        except KeyboardInterrupt:
            print(f"\n[WARN] Pipeline interrupted at step {step_num}")
            sys.exit(0)
        except Exception as e:
            logger.error(f"Step {step_num} ({step_name}) error: {e}")
            import traceback
            traceback.print_exc()
            if step_num < 4:
                sys.exit(1)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"[OK] Pipeline complete! Total time: {elapsed/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()