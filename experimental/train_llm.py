"""
LLM Training Loop
=================
Training pipeline for both from-scratch and fine-tuning approaches.
Supports mixed precision, gradient accumulation, and checkpointing.
Supports resuming training from checkpoints.
"""

import os
import json
import math
import time
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ============================================================================
# Dataset
# ============================================================================

class TextDataset(Dataset):
    """Dataset for causal language modeling from a text corpus."""

    def __init__(self, corpus_path: str, tokenizer, max_length: int = 512, stride: int = 256):
        """
        Args:
            corpus_path: Path to the text corpus file
            tokenizer: Trained tokenizer
            max_length: Maximum sequence length
            stride: Step between sequences (for overlapping windows)
        """
        self.max_length = max_length

        logger.info(f"[LOAD] Loading and tokenizing corpus from: {corpus_path}")
        text = Path(corpus_path).read_text(encoding="utf-8")

        # Tokenize entire corpus
        tokens = tokenizer.encode(text)
        logger.info(f"   Total tokens: {len(tokens):,}")

        # Create sliding window sequences
        self.examples = []
        for i in range(0, len(tokens) - max_length, stride):
            chunk = tokens[i: i + max_length]
            self.examples.append(torch.tensor(chunk, dtype=torch.long))

        # Add the last chunk if there's remaining text
        if len(tokens) > max_length:
            self.examples.append(
                torch.tensor(tokens[-max_length:], dtype=torch.long)
            )

        logger.info(f"   Created {len(self.examples)} training sequences")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens = self.examples[idx]
        return {
            "input_ids": tokens,
            "labels": tokens.clone(),
            "attention_mask": torch.ones(len(tokens), dtype=torch.long),
        }


# ============================================================================
# Training from Scratch
# ============================================================================

class LLMTrainer:
    """Training loop for the custom transformer LM."""

    def __init__(self, config=None):
        if config is None:
            from config import get_config
            config = get_config()
        self.config = config
        self.training_config = config.training
        self.device = torch.device(config.training.device)

    def train_from_scratch(
        self,
        tokenizer_path: Optional[str] = None,
        corpus_path: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        """Train a custom transformer LM from scratch.

        Args:
            tokenizer_path: Path to trained tokenizer (default: models/tokenizer/custom_bpe)
            corpus_path: Path to corpus text file (default: data/training_data/corpus.txt)
            resume_from_checkpoint: Path to checkpoint to resume from (optional)
        """
        from config import TOKENIZER_DIR, TRAINING_DATA_DIR, LLM_DIR
        from language_model import TransformerLM

        # Resolve paths
        if tokenizer_path is None:
            tokenizer_path = str(TOKENIZER_DIR / "custom_bpe")
        if corpus_path is None:
            corpus_path = str(TRAINING_DATA_DIR / "corpus.txt")

        # Load tokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        logger.info(f"[OK] Loaded tokenizer (vocab: {tokenizer.vocab_size})")

        # Update model config with tokenizer vocab size
        self.config.model.vocab_size = tokenizer.vocab_size

        # Create model
        model = TransformerLM(self.config.model)
        model = model.to(self.device)

        # Create dataset
        dataset = TextDataset(
            corpus_path=corpus_path,
            tokenizer=tokenizer,
            max_length=self.training_config.max_seq_length,
            stride=self.training_config.max_seq_length,
        )

        # Split train/val
        train_size = int(len(dataset) * self.training_config.train_split)
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        logger.info(f"[STATS] Training: {train_size} sequences, Validation: {val_size} sequences")

        # Run training
        self._train_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            output_dir=LLM_DIR,
            mode="scratch",
            resume_from_checkpoint=resume_from_checkpoint,
        )

    def finetune(
        self,
        corpus_path: Optional[str] = None,
        resume_from_checkpoint: Optional[str] = None,
    ):
        """Fine-tune a pre-trained model (DistilGPT2 or GPT-2) on domain text.

        Uses LoRA for parameter-efficient fine-tuning if configured.
        """
        from config import TRAINING_DATA_DIR, FINETUNE_DIR

        if corpus_path is None:
            corpus_path = str(TRAINING_DATA_DIR / "corpus.txt")

        ft_config = self.config.finetune
        logger.info(f"[FT] Fine-tuning: {ft_config.base_model}")

        # Load pre-trained model and tokenizer
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(ft_config.base_model)
        model = AutoModelForCausalLM.from_pretrained(ft_config.base_model)

        # Add pad token if missing
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = tokenizer.eos_token_id

        # Check for extended tokenizer and resize embeddings
        extended_tokenizer_path = str(self.config.tokenizer.save_dir / "extended_gpt2")
        if Path(extended_tokenizer_path).exists():
            logger.info(f"   Loading extended tokenizer from: {extended_tokenizer_path}")
            tokenizer = AutoTokenizer.from_pretrained(extended_tokenizer_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model.resize_token_embeddings(len(tokenizer))

        logger.info(f"✓ Loaded {ft_config.base_model} ({sum(p.numel() for p in model.parameters()):,} params)")

        # Apply LoRA if configured
        if ft_config.use_lora:
            try:
                from peft import LoraConfig, get_peft_model, TaskType

                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=ft_config.lora_r,
                    lora_alpha=ft_config.lora_alpha,
                    lora_dropout=ft_config.lora_dropout,
                    target_modules=ft_config.lora_target_modules,
                )
                model = get_peft_model(model, lora_config)
                model.print_trainable_parameters()
            except ImportError:
                logger.warning("[WARN] PEFT not available, fine-tuning all parameters")

        model = model.to(self.device)

        # Create dataset
        dataset = TextDataset(
            corpus_path=corpus_path,
            tokenizer=tokenizer,
            max_length=self.training_config.max_seq_length,
            stride=self.training_config.max_seq_length,
        )

        train_size = int(len(dataset) * self.training_config.train_split)
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        # Run training
        self._train_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            output_dir=FINETUNE_DIR,
            mode="finetune",
            resume_from_checkpoint=resume_from_checkpoint,
        )

    def _train_loop(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer,
        output_dir: Path,
        mode: str = "scratch",
        resume_from_checkpoint: Optional[str] = None,
    ):
        """Core training loop shared by both approaches."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        tc = self.training_config

        # Optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=tc.learning_rate,
            weight_decay=tc.weight_decay,
        )

        # Scheduler
        total_steps = len(train_loader) * tc.num_epochs // tc.gradient_accumulation_steps
        warmup_steps = min(tc.warmup_steps, total_steps // 10)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=tc.learning_rate * 0.1
        )

        # Mixed precision
        scaler = None
        if tc.fp16 and self.device.type == "cuda":
            scaler = torch.amp.GradScaler("cuda")
            logger.info("[INFO] Using FP16 mixed precision training")

        # Training history
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_perplexity": [],
            "learning_rate": [],
        }
        best_val_loss = float("inf")
        global_step = 0
        start_epoch = 0

        # Load checkpoint if resuming
        if resume_from_checkpoint is not None:
            checkpoint_path = Path(resume_from_checkpoint)
            if checkpoint_path.is_file():
                logger.info(f"[RESUME] Loading checkpoint from {checkpoint_path}")
                checkpoint = self._load_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler)
                start_epoch = checkpoint.get("epoch", 0)
                global_step = checkpoint.get("global_step", 0)
                best_val_loss = checkpoint.get("best_val_loss", float("inf"))
                history = checkpoint.get("history", history)
                logger.info(f"[RESUME] Resuming from epoch {start_epoch+1}, global step {global_step}, best val loss {best_val_loss:.4f}")
            else:
                logger.warning(f"[WARN] Checkpoint not found at {checkpoint_path}. Starting from scratch.")

        logger.info(f"\n{'='*60}")
        logger.info(f"Training Configuration ({mode}):")
        logger.info(f"  Epochs:             {tc.num_epochs}")
        logger.info(f"  Batch size:         {tc.batch_size}")
        logger.info(f"  Grad accumulation:  {tc.gradient_accumulation_steps}")
        logger.info(f"  Effective batch:    {tc.batch_size * tc.gradient_accumulation_steps}")
        logger.info(f"  Learning rate:      {tc.learning_rate}")
        logger.info(f"  Total steps:        {total_steps}")
        logger.info(f"  Device:             {self.device}")
        logger.info(f"{'='*60}\n")

        for epoch in range(start_epoch, tc.num_epochs):
            model.train()
            epoch_loss = 0.0
            num_batches = 0
            start_time = time.time()

            progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{tc.num_epochs}")

            for step, batch in enumerate(progress):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Forward pass
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        if mode == "scratch":
                            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                            loss = outputs["loss"]
                        else:
                            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                            loss = outputs.loss

                    loss = loss / tc.gradient_accumulation_steps
                    scaler.scale(loss).backward()
                else:
                    if mode == "scratch":
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs["loss"]
                    else:
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss

                    loss = loss / tc.gradient_accumulation_steps
                    loss.backward()

                epoch_loss += loss.item() * tc.gradient_accumulation_steps
                num_batches += 1

                # Gradient accumulation step
                if (step + 1) % tc.gradient_accumulation_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.max_grad_norm)
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    # Update progress bar
                    current_lr = scheduler.get_last_lr()[0]
                    progress.set_postfix({
                        "loss": f"{loss.item() * tc.gradient_accumulation_steps:.4f}",
                        "lr": f"{current_lr:.2e}",
                    })

                    # Optional: step-based checkpointing (if save_steps is set)
                    if tc.save_steps > 0 and global_step % tc.save_steps == 0:
                        self._save_checkpoint(
                            output_dir / f"checkpoint-step-{global_step}",
                            model, optimizer, scheduler, scaler,
                            epoch, global_step, best_val_loss, history
                        )

            # Epoch stats
            avg_train_loss = epoch_loss / num_batches
            elapsed = time.time() - start_time

            # Validation
            val_loss = self._validate(model, val_loader, mode)
            val_perplexity = math.exp(min(val_loss, 20))  # Cap to avoid overflow

            # Update history
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_loss)
            history["val_perplexity"].append(val_perplexity)
            history["learning_rate"].append(scheduler.get_last_lr()[0])

            logger.info(f"\nEpoch {epoch+1}/{tc.num_epochs} ({elapsed:.1f}s):")
            logger.info(f"  Train Loss:     {avg_train_loss:.4f}")
            logger.info(f"  Val Loss:       {val_loss:.4f}")
            logger.info(f"  Val Perplexity: {val_perplexity:.2f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_dir = output_dir / "best"
                best_dir.mkdir(parents=True, exist_ok=True)

                if mode == "scratch":
                    torch.save(model.state_dict(), best_dir / "model.pt")
                    # Save config
                    import dataclasses
                    config_dict = dataclasses.asdict(self.config.model)
                    with open(best_dir / "config.json", "w") as f:
                        json.dump(config_dict, f, indent=2)
                else:
                    model.save_pretrained(str(best_dir))

                tokenizer.save_pretrained(str(best_dir))
                logger.info(f"  [SAVE] Saved best model (val_loss: {val_loss:.4f})")

            # Periodic checkpoint (epoch-based)
            if (epoch + 1) % max(1, tc.num_epochs // tc.save_total_limit) == 0:
                ckpt_dir = output_dir / f"checkpoint-epoch-{epoch+1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if mode == "scratch":
                    torch.save(model.state_dict(), ckpt_dir / "model.pt")
                else:
                    model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))

                # Also save a latest checkpoint for resuming
                self._save_checkpoint(
                    output_dir / "latest-checkpoint",
                    model, optimizer, scheduler, scaler,
                    epoch + 1, global_step, best_val_loss, history
                )

        # Save training history
        history_file = output_dir / "training_history.json"
        history_file.write_text(json.dumps(history, indent=2))

        logger.info(f"\n{'='*60}")
        logger.info(f"Training Complete!")
        logger.info(f"  Best Val Loss:       {best_val_loss:.4f}")
        logger.info(f"  Best Val Perplexity: {math.exp(min(best_val_loss, 20)):.2f}")
        logger.info(f"  Model saved to:      {output_dir / 'best'}")
        logger.info(f"{'='*60}")

    def _save_checkpoint(self, output_dir: Path, model, optimizer, scheduler, scaler, epoch, global_step, best_val_loss, history):
        """Save a checkpoint for resuming training."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "history": history,
            "config": self.config.__dict__,  # Save config for reference
        }
        if hasattr(model, "state_dict"):
            checkpoint["model_state_dict"] = model.state_dict()
        else:
            # For PEFT models, we save the entire model state_dict
            checkpoint["model_state_dict"] = model.state_dict()
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        torch.save(checkpoint, output_dir / "checkpoint.pt")
        logger.info(f"[CHECKPOINT] Saved checkpoint to {output_dir / 'checkpoint.pt'}")

    def _load_checkpoint(self, checkpoint_path: Path, model, optimizer, scheduler, scaler):
        """Load a checkpoint and restore training state."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        return checkpoint

    @torch.no_grad()
    def _validate(self, model, val_loader, mode="scratch"):
        """Compute validation loss."""
        model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            if mode == "scratch":
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"]
            else:
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            total_loss += loss.item()
            num_batches += 1

        model.train()
        return total_loss / max(num_batches, 1)


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train custom LLM")
    parser.add_argument(
        "--mode",
        choices=["scratch", "finetune", "both"],
        default="both",
        help="Training mode: from scratch, fine-tune, or both",
    )
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--corpus", type=str, help="Path to corpus file")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    from config import get_config
    config = get_config()

    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr

    trainer = LLMTrainer(config)

    if args.mode in ("scratch", "both"):
        logger.info(f"\n{'='*60}")
        logger.info(f"PHASE 1: Training from Scratch")
        logger.info(f"{'='*60}")
        trainer.train_from_scratch(corpus_path=args.corpus, resume_from_checkpoint=args.resume)

    if args.mode in ("finetune", "both"):
        logger.info(f"\n{'='*60}")
        logger.info(f"PHASE 2: Fine-tuning Pre-trained Model")
        logger.info(f"{'='*60}")
        trainer.finetune(corpus_path=args.corpus, resume_from_checkpoint=args.resume)