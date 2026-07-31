"""
Custom Tokenizer Training
=========================
Train a BPE tokenizer on the extracted corpus, or extend an existing
GPT-2 tokenizer with domain-specific vocabulary.
"""

import json
import logging
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)


class TokenizerTrainer:
    """Train a custom tokenizer on domain-specific text."""

    def __init__(self, config=None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config.tokenizer
        self.training_config = config.training

    def train_from_scratch(self, corpus_files: Optional[List[str]] = None) -> "PreTrainedTokenizerFast":
        """Train a new BPE tokenizer from scratch.
        
        Args:
            corpus_files: List of text file paths. If None, uses corpus.txt from training data.
            
        Returns:
            Trained tokenizer
        """
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders
        from transformers import PreTrainedTokenizerFast

        if corpus_files is None:
            from config import TRAINING_DATA_DIR
            corpus_path = TRAINING_DATA_DIR / "corpus.txt"
            if not corpus_path.exists():
                raise FileNotFoundError(
                    f"Corpus file not found: {corpus_path}\n"
                    "Run data_processing.py first to extract text from PDFs."
                )
            corpus_files = [str(corpus_path)]

        logger.info(f"[TRAIN] Training {self.config.model_type.upper()} tokenizer from scratch")
        logger.info(f"   Vocab size: {self.config.vocab_size}")
        logger.info(f"   Training on {len(corpus_files)} file(s)")

        # Create tokenizer
        if self.config.model_type == "bpe":
            tokenizer = Tokenizer(models.BPE(unk_token=self.config.unk_token))
            trainer = trainers.BpeTrainer(
                vocab_size=self.config.vocab_size,
                min_frequency=self.config.min_frequency,
                special_tokens=[
                    self.config.pad_token,
                    self.config.unk_token,
                    self.config.bos_token,
                    self.config.eos_token,
                    self.config.sep_token,
                ],
                show_progress=True,
            )
        elif self.config.model_type == "wordpiece":
            tokenizer = Tokenizer(models.WordPiece(unk_token=self.config.unk_token))
            trainer = trainers.WordPieceTrainer(
                vocab_size=self.config.vocab_size,
                min_frequency=self.config.min_frequency,
                special_tokens=[
                    self.config.pad_token,
                    self.config.unk_token,
                    self.config.bos_token,
                    self.config.eos_token,
                    self.config.sep_token,
                ],
                show_progress=True,
            )
        else:
            raise ValueError(f"Unknown tokenizer type: {self.config.model_type}")

        # Pre-tokenizer: split on whitespace and punctuation
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)

        # Train
        tokenizer.train(corpus_files, trainer)

        # Post-processing: add BOS/EOS
        bos_id = tokenizer.token_to_id(self.config.bos_token)
        eos_id = tokenizer.token_to_id(self.config.eos_token)
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{self.config.bos_token} $A {self.config.eos_token}",
            pair=f"{self.config.bos_token} $A {self.config.sep_token} $B {self.config.eos_token}",
            special_tokens=[
                (self.config.bos_token, bos_id),
                (self.config.eos_token, eos_id),
                (self.config.sep_token, tokenizer.token_to_id(self.config.sep_token)),
            ],
        )

        # Decoder
        tokenizer.decoder = decoders.ByteLevel()

        # Wrap in HuggingFace tokenizer
        hf_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            bos_token=self.config.bos_token,
            eos_token=self.config.eos_token,
            unk_token=self.config.unk_token,
            pad_token=self.config.pad_token,
            sep_token=self.config.sep_token,
        )

        # Save
        save_dir = self.config.save_dir / "custom_bpe"
        save_dir.mkdir(parents=True, exist_ok=True)
        hf_tokenizer.save_pretrained(str(save_dir))

        # Save vocab stats
        stats = {
            "type": self.config.model_type,
            "vocab_size": hf_tokenizer.vocab_size,
            "corpus_files": corpus_files,
        }
        stats_file = save_dir / "training_stats.json"
        stats_file.write_text(json.dumps(stats, indent=2))

        logger.info(f"[OK] Tokenizer trained and saved to: {save_dir}")
        logger.info(f"  Vocabulary size: {hf_tokenizer.vocab_size}")

        return hf_tokenizer

    def extend_existing(self, corpus_files: Optional[List[str]] = None) -> "PreTrainedTokenizerFast":
        """Extend an existing tokenizer (GPT-2) with domain vocabulary.
        
        This approach:
        1. Loads the base GPT-2 tokenizer
        2. Trains a new tokenizer on domain text
        3. Adds new tokens from domain tokenizer to GPT-2 tokenizer
        """
        from transformers import AutoTokenizer

        if corpus_files is None:
            from config import TRAINING_DATA_DIR
            corpus_path = TRAINING_DATA_DIR / "corpus.txt"
            corpus_files = [str(corpus_path)]

        logger.info(f"[EXTEND] Extending {self.config.base_tokenizer} tokenizer with domain vocabulary")

        # Load base tokenizer
        base_tokenizer = AutoTokenizer.from_pretrained(self.config.base_tokenizer)
        original_size = len(base_tokenizer)

        # Read corpus to find new domain-specific tokens
        corpus_text = ""
        for f in corpus_files:
            corpus_text += Path(f).read_text(encoding="utf-8")

        # Train a small temporary tokenizer to find domain tokens
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers
        temp_tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        temp_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        temp_trainer = trainers.BpeTrainer(
            vocab_size=5000,  # Small vocab to find key domain terms
            min_frequency=5,
            special_tokens=["<unk>"],
        )
        temp_tokenizer.train_from_iterator([corpus_text], trainer=temp_trainer)

        # Get new tokens not in base tokenizer
        temp_vocab = temp_tokenizer.get_vocab()
        new_tokens = [
            token for token in temp_vocab.keys()
            if token not in base_tokenizer.get_vocab()
            and len(token) > 2  # Skip very short tokens
            and not token.startswith("Ġ")  # Skip space-prefixed variants initially
        ]

        # Add up to 5000 new tokens
        new_tokens = new_tokens[:5000]
        if new_tokens:
            base_tokenizer.add_tokens(new_tokens)

        # Save
        save_dir = self.config.save_dir / "extended_gpt2"
        save_dir.mkdir(parents=True, exist_ok=True)
        base_tokenizer.save_pretrained(str(save_dir))

        stats = {
            "base_model": self.config.base_tokenizer,
            "original_vocab_size": original_size,
            "new_tokens_added": len(new_tokens),
            "final_vocab_size": len(base_tokenizer),
        }
        stats_file = save_dir / "extension_stats.json"
        stats_file.write_text(json.dumps(stats, indent=2))

        logger.info(f"[OK] Extended tokenizer saved to: {save_dir}")
        logger.info(f"  Original vocab: {original_size}")
        logger.info(f"  New tokens:     {len(new_tokens)}")
        logger.info(f"  Final vocab:    {len(base_tokenizer)}")

        return base_tokenizer

    def train(self, corpus_files: Optional[List[str]] = None):
        """Train tokenizer using configured method."""
        if self.config.extend_existing:
            return self.extend_existing(corpus_files)
        else:
            return self.train_from_scratch(corpus_files)

    @staticmethod
    def load_tokenizer(path: str) -> "PreTrainedTokenizerFast":
        """Load a trained tokenizer from disk."""
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train custom tokenizer")
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Extend GPT-2 tokenizer instead of training from scratch",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        help="Path to corpus file (default: data/training_data/corpus.txt)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32000,
        help="Vocabulary size for from-scratch training",
    )
    args = parser.parse_args()

    from config import get_config
    config = get_config()

    if args.extend:
        config.tokenizer.extend_existing = True
    if args.vocab_size:
        config.tokenizer.vocab_size = args.vocab_size

    corpus_files = [args.corpus] if args.corpus else None

    trainer = TokenizerTrainer(config)
    tokenizer = trainer.train(corpus_files)

    # Test the tokenizer
    test_text = "The binary search tree has a time complexity of O(log n) for search operations."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    print(f"\nTest encoding:")
    print(f"  Input:   {test_text}")
    print(f"  Tokens:  {tokens}")
    print(f"  Decoded: {decoded}")
    print(f"  # tokens: {len(tokens)}")
