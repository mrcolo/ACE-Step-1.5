#!/usr/bin/env python3
"""
Train LoRA for audio-to-audio transformation using ACE-Step.
Runs directly in ACE-Step environment.
"""
import sys
import os
from pathlib import Path

# Add stems to path
sys.path.insert(0, '/home/fcolo/stems')

import torch
import torch.nn.functional as F
import soundfile as sf
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from loguru import logger

from stems.data import create_stem_dataset
from acestep.handler import AceStepHandler

# Training config
EPOCHS = 100
BATCH_SIZE = 2
LR = 1e-4
LORA_R = 8
LORA_ALPHA = 16
SAMPLE_EVERY = 1
SAVE_EVERY = 10
OUTPUT_DIR = Path("/home/fcolo/stems/lora_output")

# Turbo timesteps
TIMESTEPS = [1.0, 0.9545, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3]


def inject_lora(model, r=8, alpha=16):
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
    """Compute flow matching loss for audio-to-audio."""
    dry = batch["dry"].to(device).to(vae.dtype)  # [B, 2, T]
    wet = batch["wet"].to(device).to(vae.dtype)
    prompts = batch["prompt"]
    
    B = dry.shape[0]
    
    with torch.no_grad():
        # Encode audio
        dry_latent = vae.encode(dry).latent_dist.sample().transpose(1, 2)  # [B, T, 64]
        wet_latent = vae.encode(wet).latent_dist.sample().transpose(1, 2)
        
        dry_latent = dry_latent.to(dtype)
        wet_latent = wet_latent.to(dtype)
        
        T_lat = wet_latent.shape[1]
        
        # Encode text
        text_hidden_list = []
        for prompt in prompts:
            inputs = tokenizer(
                f"Transform audio: {prompt}",
                padding="max_length", max_length=256,
                truncation=True, return_tensors="pt"
            )
            hidden = text_encoder(inputs.input_ids.to(device)).last_hidden_state.to(dtype)
            text_hidden_list.append(hidden)
        
        text_hidden = torch.cat(text_hidden_list, dim=0)  # [B, L, D]
        text_mask = torch.ones(B, 256, device=device, dtype=dtype)
        
        # Minimal lyrics encoding
        lyric_inputs = tokenizer(
            ["[Instrumental]"] * B,
            padding="max_length", max_length=512,
            truncation=True, return_tensors="pt"
        )
        lyric_hidden = text_encoder.embed_tokens(lyric_inputs.input_ids.to(device)).to(dtype)
        lyric_mask = torch.ones(B, 512, device=device, dtype=dtype)
        
        # Empty refer audio placeholder - [B, 1, 64] with one dummy token per sample
        # refer_audio_order_mask indicates how many refer tokens per sample (1 each)
        refer_hidden = torch.zeros(B, 1, 64, device=device, dtype=dtype)
        refer_mask = torch.ones(B, device=device, dtype=torch.long)  # 1 token per sample
        
        # Encode conditions
        encoder_hidden, encoder_mask = model.encoder(
            text_hidden_states=text_hidden,
            text_attention_mask=text_mask,
            lyric_hidden_states=lyric_hidden,
            lyric_attention_mask=lyric_mask,
            refer_audio_acoustic_hidden_states_packed=refer_hidden,
            refer_audio_order_mask=refer_mask,
        )
        
        # Context: [dry_latent, mask]
        chunk_mask = torch.ones(B, T_lat, 64, device=device, dtype=dtype)
        context = torch.cat([dry_latent, chunk_mask], dim=-1)
        attn_mask = torch.ones(B, T_lat, device=device, dtype=dtype)
    
    # Flow matching
    noise = torch.randn_like(wet_latent)
    idx = torch.randint(0, len(TIMESTEPS), (B,), device=device)
    t = torch.tensor(TIMESTEPS, device=device, dtype=dtype)[idx]
    t_ = t.view(B, 1, 1)
    
    x_t = t_ * noise + (1 - t_) * wet_latent
    
    # Forward
    pred = model.decoder(
        hidden_states=x_t,
        timestep=t,
        timestep_r=t,
        attention_mask=attn_mask,
        encoder_hidden_states=encoder_hidden,
        encoder_attention_mask=encoder_mask,
        context_latents=context,
    )[0]
    
    # Loss
    target = noise - wet_latent
    return F.mse_loss(pred, target)


def generate_sample(model, vae, text_encoder, tokenizer, dry_audio, prompt, device, dtype, steps=8):
    """Generate sample using trained model."""
    model.eval()
    
    with torch.no_grad():
        dry = dry_audio.unsqueeze(0).to(device).to(vae.dtype)
        dry_latent = vae.encode(dry).latent_dist.sample().transpose(1, 2).to(dtype)
        T_lat = dry_latent.shape[1]
        
        # Encode prompt
        inputs = tokenizer(f"Transform audio: {prompt}", padding="max_length", max_length=256, truncation=True, return_tensors="pt")
        text_hidden = text_encoder(inputs.input_ids.to(device)).last_hidden_state.to(dtype)
        text_mask = torch.ones(1, 256, device=device, dtype=dtype)
        
        lyric_inputs = tokenizer("[Instrumental]", padding="max_length", max_length=512, truncation=True, return_tensors="pt")
        lyric_hidden = text_encoder.embed_tokens(lyric_inputs.input_ids.to(device)).to(dtype)
        lyric_mask = torch.ones(1, 512, device=device, dtype=dtype)
        
        refer_hidden = torch.zeros(1, 1, 64, device=device, dtype=dtype)
        refer_mask = torch.zeros(1, device=device, dtype=torch.long)  # batch index 0
        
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
        
        # Decode
        audio = vae.decode(x.transpose(1, 2).to(vae.dtype)).sample
    
    model.train()
    return audio.squeeze(0).cpu()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "samples").mkdir(exist_ok=True)
    (OUTPUT_DIR / "checkpoints").mkdir(exist_ok=True)
    
    # TensorBoard
    writer = SummaryWriter(OUTPUT_DIR / "tensorboard")
    
    logger.info("=== Stems LoRA Training ===")
    
    # Init ACE-Step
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
    
    # Dataset
    logger.info("Loading dataset...")
    dataset = create_stem_dataset("add_drums", split="train")
    
    # Split
    train_len = int(len(dataset) * 0.95)
    val_len = len(dataset) - train_len
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_len, val_len])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    logger.info(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    
    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=LR, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS * len(train_loader))
    
    # Training
    best_val_loss = float('inf')
    model.decoder.train()
    
    log_file = OUTPUT_DIR / "training.log"
    
    for epoch in range(EPOCHS):
        # Train
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch in pbar:
            loss = compute_loss(model, vae, text_encoder, tokenizer, batch, device, dtype)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        train_loss /= len(train_loader)
        
        # Validate
        model.decoder.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                val_loss += compute_loss(model, vae, text_encoder, tokenizer, batch, device, dtype).item()
        val_loss /= len(val_loader)
        model.decoder.train()
        
        # Log
        log_msg = f"Epoch {epoch+1}/{EPOCHS} - Train: {train_loss:.4f}, Val: {val_loss:.4f}"
        logger.info(log_msg)
        
        with open(log_file, "a") as f:
            f.write(log_msg + "\n")
        
        # TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch + 1)
        writer.add_scalar("Loss/val", val_loss, epoch + 1)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch + 1)
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / "best")
            logger.info(f"  New best! val_loss={val_loss:.4f}")
        
        # Periodic save
        if (epoch + 1) % SAVE_EVERY == 0:
            model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / f"epoch_{epoch+1}")
        
        # Generate sample
        if (epoch + 1) % SAMPLE_EVERY == 0:
            logger.info("  Generating sample...")
            sample_batch = next(iter(val_loader))
            dry_audio = sample_batch["dry"][0]
            prompt = sample_batch["prompt"][0]
            
            output = generate_sample(model, vae, text_encoder, tokenizer, dry_audio, prompt, device, dtype)
            
            # Save [dry | output | wet]
            wet_audio = sample_batch["wet"][0]
            silence = torch.zeros(2, 24000)  # 0.5s gap
            combined = torch.cat([dry_audio, silence, output, silence, wet_audio], dim=1)
            
            sf.write(OUTPUT_DIR / "samples" / f"epoch_{epoch+1:03d}.wav", combined.numpy().T, 48000)
            logger.info(f"  Sample saved: epoch_{epoch+1:03d}.wav")
    
    # Final save
    model.decoder.save_pretrained(OUTPUT_DIR / "checkpoints" / "final")
    writer.close()
    logger.info(f"Training complete! Best val_loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
