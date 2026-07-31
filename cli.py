"""
Rich CLI Interface
==================
Beautiful command-line interface for the RAG system using Rich library.
"""

import sys
import time
from typing import Optional


def create_cli():
    """Create and run the rich CLI interface."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.markdown import Markdown
        from rich.text import Text
        from rich.prompt import Prompt
        from rich import box
    except ImportError:
        print("Rich library not installed. Install with: pip install rich")
        print("Falling back to basic CLI...")
        return basic_cli()

    console = Console()

    # Header
    console.print()
    console.print(Panel.fit(
        "[bold cyan] College Study RAG System[/bold cyan]\n"
        "[dim]Custom LLM with Retrieval-Augmented Generation[/dim]",
        border_style="cyan",
        padding=(1, 4),
    ))

    # Initialize engine
    console.print("\n[yellow] Initializing...[/yellow]")

    from inference import InferenceEngine
    from config import get_config

    config = get_config()
    engine = InferenceEngine(config=config)

    try:
        engine.initialize()
    except Exception as e:
        console.print(f"[red]Error initializing: {e}[/red]")
        console.print("[yellow]Continuing in retrieval-only mode...[/yellow]")
        engine._initialized = True
        engine._generation_available = False
        from rag_pipeline import RAGPipeline
        engine.pipeline = RAGPipeline(config=config)

    # Help text
    console.print()
    help_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    help_table.add_column(style="bold green")
    help_table.add_column(style="dim")
    help_table.add_row("Type a question", "Ask about your study materials")
    help_table.add_row("/sources", "Toggle source display")
    help_table.add_row("/topk N", "Set number of retrieved passages")
    help_table.add_row("/temp N", "Set generation temperature")
    help_table.add_row("/stats", "Show vector store statistics")
    help_table.add_row("/help", "Show this help")
    help_table.add_row("/quit", "Exit")
    console.print(Panel(help_table, title="Commands", border_style="dim"))

    # Settings
    show_sources = config.interface.show_sources
    top_k = config.rag.top_k
    temperature = config.rag.temperature

    # Main loop
    while True:
        try:
            console.print()
            question = Prompt.ask("[bold green][?] Question[/bold green]")

            if not question.strip():
                continue

            # Handle commands
            if question.startswith("/"):
                cmd = question.lower().strip()

                if cmd in ("/quit", "/exit", "/q"):
                    console.print("[dim]Goodbye! [/dim]")
                    break

                elif cmd == "/sources":
                    show_sources = not show_sources
                    console.print(f"[cyan]Sources display: {'ON' if show_sources else 'OFF'}[/cyan]")
                    continue

                elif cmd.startswith("/topk"):
                    try:
                        top_k = int(cmd.split()[1])
                        console.print(f"[cyan]Top-K set to: {top_k}[/cyan]")
                    except (IndexError, ValueError):
                        console.print(f"[cyan]Current Top-K: {top_k}[/cyan]")
                    continue

                elif cmd.startswith("/temp"):
                    try:
                        temperature = float(cmd.split()[1])
                        console.print(f"[cyan]Temperature set to: {temperature}[/cyan]")
                    except (IndexError, ValueError):
                        console.print(f"[cyan]Current temperature: {temperature}[/cyan]")
                    continue

                elif cmd == "/stats":
                    try:
                        from vector_store import VectorStore
                        store = VectorStore(config=config)
                        stats = store.stats()
                        stats_table = Table(title="Vector Store Statistics", box=box.ROUNDED)
                        stats_table.add_column("Metric", style="cyan")
                        stats_table.add_column("Value", style="white")
                        for k, v in stats.items():
                            stats_table.add_row(k, str(v))
                        console.print(stats_table)
                    except Exception as e:
                        console.print(f"[red]Error getting stats: {e}[/red]")
                    continue

                elif cmd == "/help":
                    console.print(Panel(help_table, title="Commands", border_style="dim"))
                    continue

                else:
                    console.print(f"[red]Unknown command: {cmd}[/red]")
                    continue

            # Ask question
            with console.status("[bold yellow]Thinking...[/bold yellow]"):
                result = engine.ask(
                    question=question,
                    top_k=top_k,
                    temperature=temperature,
                    show_sources=show_sources,
                )

            # Display answer
            answer_panel = Panel(
                Markdown(result["answer"]),
                title="[bold white]Answer[/bold white]",
                border_style="green",
                padding=(1, 2),
            )
            console.print(answer_panel)

            # Display sources
            if show_sources and result.get("sources"):
                source_table = Table(
                    title="[SOURCES] Sources",
                    box=box.SIMPLE_HEAVY,
                    show_lines=True,
                )
                source_table.add_column("#", style="dim", width=3)
                source_table.add_column("Source", style="cyan")
                source_table.add_column("Score", style="green", width=8)
                source_table.add_column("Preview", style="dim", max_width=60)

                for i, s in enumerate(result["sources"][:config.interface.max_sources_display], 1):
                    source_table.add_row(
                        str(i),
                        s["source"],
                        f"{s['score']:.3f}",
                        s.get("preview", "")[:60],
                    )
                console.print(source_table)

            # Time taken
            console.print(f"[dim][TIME] {result['time_taken']:.1f}s[/dim]", justify="right")

        except KeyboardInterrupt:
            console.print("\n[dim]Goodbye! [/dim]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")


def basic_cli():
    """Basic CLI fallback without Rich library."""
    from inference import InferenceEngine

    engine = InferenceEngine()

    print("\n[CHAT] College Study RAG System")
    print("=" * 50)
    print("Type your question (or 'quit' to exit)\n")

    while True:
        try:
            question = input("[?] Question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue

            result = engine.ask(question)

            print(f"\n[NOTE] Answer ({result['time_taken']:.1f}s):")
            print(result["answer"])

            if result.get("sources"):
                print(f"\n[SOURCES] Sources:")
                for s in result["sources"]:
                    print(f"  - [{s['score']:.2f}] {s['source']}")

            print()

        except KeyboardInterrupt:
            break

    print("Goodbye!")


if __name__ == "__main__":
    create_cli()
