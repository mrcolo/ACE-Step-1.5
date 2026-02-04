#!/usr/bin/env python3
"""
Train LoRA for ALL audio-to-audio effects using ACE-Step.
Tasks: add_drums, add_bass, add_vocals, add_melody, remove_drums, remove_vocals

Optimized for RTX 3090 24GB - maxes out GPU memory and compute.
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, '/home/fcolo/stems')

import torch
import torch.nn.functional as F
import soundfile as sf
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter
# Mixed precision not needed - using bfloat16 natively
from tqdm import tqdm
from loguru import logger
import random

from stems.data import create_stem_dataset
from acestep.handler import AceStepHandler

# =============================================================================
# CONFIG - Optimized for RTX 3090 24GB
# =============================================================================
EPOCHS = 100
BATCH_SIZE = 8                    # Max it out
GRADIENT_ACCUMULATION = 2         # Effective batch size = 16
LR = 2e-4                         # Slightly higher for faster convergence
LORA_R = 512                      # YOLO
LORA_ALPHA = 1024
WARMUP_EPOCHS = 2
SAMPLE_EVERY = 1                  # Sample every epoch
SAVE_EVERY = 10
OUTPUT_DIR = Path("/home/fcolo/stems/lora_output_all")

# All tasks to train on
TASKS = [
    "add_drums",
    "add_bass", 
    "add_vocals",
    "add_melody",
    "remove_drums",
    "remove_vocals",
]

# Turbo timesteps for fast inference
TIMESTEPS = [1.0, 0.9545, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3]


def inject_lora(model, r=16, alpha=32):
    """Inject LoRA into DiT decoder."""
    from peft import get_peft_model, LoraConfig, TaskType
    
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    
    model.decoder = get_peft_model(model.decoder, config)
    
    # Freeze non-LoRA params
    for name, param in model.named_parameters():
        if 'lora_' not in name:
            param.requires_grad = False
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"LoRA: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
    
    return model


def compute_loss(model, vae, text_encoder, tokenizer, batch, device, dtype):
    """Compute flow matching loss with mixed precision."""
    dry = batch["dry"].to(device, non_blocking=True).to(vae.dtype)
    wet = batch["wet"].to(device, non_blocking=True).to(vae.dtype)
    prompts = batch["prompt"]
    
    B = dry.shape[0]
    
    with torch.no_grad():
        # Encode audio
        dry_latent = vae.encode(dry).latent_dist.sample().transpose(1, 2)
        wet_latent = vae.encode(wet).latent_dist.sample().transpose(1, 2)
        
        dry_latent = dry_latent.to(dtype)
        wet_latent = wet_latent.to(dtype)
        
        T_lat = wet_latent.shape[1]
        
        # Encode text (batched)
        text_hidden_list = []
        for prompt in prompts:
            inputs = tokenizer(
                f"Transform audio: {prompt}",
                padding="max_length", max_length=256,
                truncation=True, return_tensors="pt"
            )
            hidden = text_encoder(inputs.input_ids.to(device)).last_hidden_state.to(dtype)
            text_hidden_list.append(hidden)
        
        text_hidden = torch.cat(text_hidden_list, dim=0)
        text_mask = torch.ones(B, 256, device=device, dtype=dtype)
        
        # Minimal lyrics encoding
        lyric_inputs = tokenizer(
            ["[Instrumental]"] * B,
            padding="max_length", max_length=512,
            truncation=True, return_tensors="pt"
        )
        lyric_hidden = text_encoder.embed_tokens(lyric_inputs.input_ids.to(device)).to(dtype)
        lyric_mask = torch.ones(B, 512, device=device, dtype=dtype)
        
        # Refer audio placeholder - each sample gets its batch index
        refer_hidden = torch.zeros(B, 1, 64, device=device, dtype=dtype)
        refer_mask = torch.arange(B, device=device, dtype=torch.long)
        
        # Encode conditions
        encoder_hidden, encoder_mask = model.encoder(
            text_hidden_states=text_hidden,
            text_attention_mask=text_mask,
            lyric_hidden_states=lyric_hidden,
            lyric_attention_mask=lyric_mask,
            refer_audio_acoustic_hidden_states_packed=refer_hidden,
            refer_audio_order_mask=refer_mask,
        )
        
        # Context
        chunk_mask = torch.ones(B, T_lat, 64, device=device, dtype=dtype)
        context = torch.cat([dry_latent, chunk_mask], dim=-1)
        attn_mask = torch.ones(B, T_lat, device=device, dtype=dtype)
    
    # Flow matching
    noise = torch.randn_like(wet_latent)
    idx = torch.randint(0, len(TIMESTEPS), (B,), device=device)
    t = torch.tensor(TIMESTEPS, device=device, dtype=dtype)[idx]
    t_ = t.view(B, 1, 1)
    
    x_t = t_ * noise + (1 - t_) * wet_latent
    
    pred = model.decoder(
        hidden_states=x_t,
        timestep=t,
        timestep_r=t,
        attention_mask=attn_mask,
        encoder_hidden_states=encoder_hidden,
        encoder_attention_mask=encoder_mask,
        context_latents=context,
    )[0]
    
    target = noise - wet_latent
    loss = F.mse_loss(pred, target)
    
    return loss


@torch.no_grad()
def generate_sample(model, vae, text_encoder, tokenizer, dry_audio, prompt, device, dtype, steps=8):
    """Generate sample for TensorBoard visualization."""
    model.eval()
    
    dry = dry_audio.unsqueeze(0).to(device).to(vae.dtype)
    dry_latent = vae.encode(dry).latent_dist.sample().transpose(1, 2).to(dtype)
    T_lat = dry_latent.shape[1]
    
    # Text encoding
    inputs = tokenizer(f"Transform audio: {prompt}", padding="max_length", max_length=256, truncation=True, return_tensors="pt")
    text_hidden = text_encoder(inputs.input_ids.to(device)).last_hidden_state.to(dtype)
    text_mask = torch.ones(1, 256, device=device, dtype=dtype)
    
    lyric_inputs = tokenizer("[Instrumental]", padding="max_length", max_length=512, truncation=True, return_tensors="pt")
    lyric_hidden = text_encoder.embed_tokens(lyric_inputs.input_ids.to(device)).to(dtype)
    lyric_mask = torch.ones(1, 512, device=device, dtype=dtype)
    
    refer_hidden = torch.zeros(1, 1, 64, device=device, dtype=dtype)
    refer_mask = torch.zeros(1, device=device, dtype=torch.long)
    
    encoder_hidden, encoder_mask = model.encoder(
        text_hidden_states=text_hidden, text_attention_mask=text_mask,
        lyric_hidden_states=lyric_hidden, lyric_attention_mask=lyric_mask,
        refer_audio_acoustic_hidden_states_packed=refer_hidden, refer_audio_order_mask=refer_mask,
    )
    
    chunk_mask = torch.ones(1, T_lat, 64, device=device, dtype=dtype)
    context = torch.cat([dry_latent, chunk_mask], dim=-1)
    attn_mask = torch.ones(1, T_lat, device=device, dtype=dtype)
    
    # Sampling
    x = torch.randn(1, T_lat, 64, device=device, dtype=dtype)
    dt = 1.0 / steps
    
    for i in range(steps):
        t = torch.full((1,), 1.0 - i * dt, device=device, dtype=dtype)
        pred = model.decoder(
            hidden_states=x, timestep=t, timestep_r=t,
            attention_mask=attn_mask, encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=encoder_mask, context_latents=context,
        )[0]
        x = x - dt * pred
    
    audio = vae.decode(x.transpose(1, 2).to(vae.dtype)).sample
    model.train()
    return audio.squeeze(0).cpu()


def main():
    # Setup output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "samples").mkdir(exist_ok=True)
    (OUTPUT_DIR / "checkpoints").mkdir(exist_ok=True)
    
    writer = SummaryWriter(OUTPUT_DIR / "tensorboard")
    
    logger.info("=" * 60)
    logger.info("  STEMS LoRA Training - ALL EFFECTS")
    logger.info("=" * 60)
    logger.info(f"Tasks: {', '.join(TASKS)}")
    logger.info(f"Batch: {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    logger.info(f"LoRA rank: {LORA_R}, alpha: {LORA_ALPHA}")
    
    # Load ACE-Step
    logger.info("Loading ACE-Step...")
    handler = AceStepHandler()
    status, success = handler.initialize_service(
        project_root=".",
        config_path="acestep-v15-turbo",
        device="cuda",
    )
    
    if not success:
        logger.error(f"Failed: {status}")
        return
    
    logger.info(status)
    
    model = handler.model
    vae = handler.vae
    text_encoder = handler.text_encoder
    tokenizer = handler.text_tokenizer
    device = handler.device
    dtype = handler.dtype
    
    # Inject LoRA
    logger.info("Injecting LoRA...")
    model = inject_lora(model, LORA_R, LORA_ALPHA)
    
    # Load ALL datasets with per-task train/val splits
    logger.info("Loading datasets for all tasks...")
    train_datasets = []
    val_datasets = []
    task_datasets_val = {}  # For sample generation (held-out data only!)
    
    for task in TASKS:
        try:
            ds = create_stem_dataset(task, split="train")
            if ds and len(ds) > 0:
                # Split THIS task's data 95/5
                task_train_len = int(len(ds) * 0.95)
                task_val_len = len(ds) - task_train_len
                task_train, task_val = torch.utils.data.random_split(
                    ds, [task_train_len, task_val_len],
                    generator=torch.Generator().manual_seed(42)  # Reproducible split
                )
                train_datasets.append(task_train)
                val_datasets.append(task_val)
                task_datasets_val[task] = task_val  # Store val split for sample generation
                logger.info(f"  {task}: {task_train_len} train / {task_val_len} val")
        except Exception as e:
            logger.warning(f"  {task}: FAILED - {e}")
    
    if not train_datasets:
        logger.error("No datasets loaded!")
        return
    
    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)
    logger.info(f"Total: {len(train_ds)} train / {len(val_ds)} val across {len(train_datasets)} tasks")
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=2,
        pin_memory=True,
    )
    
    logger.info(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    
    # Optimizer with warmup
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=LR, weight_decay=0.01)
    
    # Cosine annealing with warm restarts
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    # Training state
    best_val_loss = float('inf')
    model.decoder.train()
    global_step = 0
    
    log_file = OUTPUT_DIR / "training.log"
    
    logger.info(f"\nStarting training for {EPOCHS} epochs...")
    logger.info(f"GPU Memory: {torch.cuda.memory_allocated()/1e9:.1f}GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
    
    for epoch in range(EPOCHS):
        # === TRAIN ===
        train_loss = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, batch in enumerate(pbar):
            loss = compute_loss(model, vae, text_encoder, tokenizer, batch, device, dtype)
            loss = loss / GRADIENT_ACCUMULATION
            loss.backward()
            
            if (batch_idx + 1) % GRADIENT_ACCUMULATION == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
            
            train_loss += loss.item() * GRADIENT_ACCUMULATION
            pbar.set_postfix(loss=f"{loss.item() * GRADIENT_ACCUMULATION:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        
        train_loss /= len(train_loader)
        scheduler.step()
        
        # === VALIDATE ===
        model.decoder.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                val_loss += compute_loss(model, vae, text_encoder, tokenizer, batch, device, dtype).item()
        val_loss /= len(val_loader)
        model.decoder.train()
        
        # === LOG ===
        log_msg = f"Epoch {epoch+1}/{EPOCHS} - Train: {train_loss:.4f}, Val: {val_loss:.4f}"
        logger.info(log_msg)
        
        with open(log_file, "a") as f:
            f.write(log_msg + "\n")
        
        writer.add_scalar("Loss/train", train_loss, epoch + 1)
        writer.add_scalar("Loss/val", val_loss, epoch + 1)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch + 1)
        writer.add_scalar("GPU_Memory_GB", torch.cuda.memory_allocated()/1e9, epoch + 1)
        
        # === SAVE BEST ===
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / "best")
            logger.info(f"  ✓ New best! val_loss={val_loss:.4f}")
        
        # === PERIODIC SAVE ===
        if (epoch + 1) % SAVE_EVERY == 0:
            model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / f"epoch_{epoch+1:03d}")
        
        # === GENERATE SAMPLES ===
        if (epoch + 1) % SAMPLE_EVERY == 0:
            logger.info("  Generating samples from VALIDATION set...")
            (OUTPUT_DIR / "samples" / f"epoch_{epoch+1:03d}").mkdir(exist_ok=True)
            
            for task_name, task_val_ds in task_datasets_val.items():
                try:
                    # Get random sample from VALIDATION split (not training data!)
                    idx = random.randint(0, len(task_val_ds) - 1)
                    sample = task_val_ds[idx]
                    dry_audio = sample["dry"]
                    wet_audio = sample["wet"]
                    prompt = sample["prompt"]
                    
                    # Generate
                    output = generate_sample(model, vae, text_encoder, tokenizer, dry_audio, prompt, device, dtype)
                    
                    # Save audio file
                    silence = torch.zeros(2, 24000)
                    combined = torch.cat([dry_audio, silence, output, silence, wet_audio], dim=1)
                    
                    sample_path = OUTPUT_DIR / "samples" / f"epoch_{epoch+1:03d}" / f"{task_name}.wav"
                    sf.write(sample_path, combined.numpy().T, 48000)
                    
                    # Log to TensorBoard
                    writer.add_audio(f"Samples/{task_name}/dry", dry_audio.unsqueeze(0), epoch + 1, sample_rate=48000)
                    writer.add_audio(f"Samples/{task_name}/generated", output.unsqueeze(0), epoch + 1, sample_rate=48000)
                    writer.add_audio(f"Samples/{task_name}/target", wet_audio.unsqueeze(0), epoch + 1, sample_rate=48000)
                    
                except Exception as e:
                    logger.warning(f"  Sample generation failed for {task_name}: {e}")
            
            logger.info(f"  Samples saved to epoch_{epoch+1:03d}/")
    
    # Final save
    model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / "final")
    writer.close()
    logger.info(f"\n{'='*60}")
    logger.info(f"Training complete! Best val_loss: {best_val_loss:.4f}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
