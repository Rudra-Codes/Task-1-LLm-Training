import os
import math
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    get_cosine_schedule_with_warmup,
)
import requests
from tqdm import tqdm

# Training ke parameters
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID       = "gpt2"   # updated model ID
SEQ_LEN        = 256
BATCH_SIZE     = 8
GRAD_ACCUM     = 4
EPOCHS         = 15
LR             = 2e-5
WARMUP_RATIO   = 0.05
SAVE_EVERY     = 500
CHECKPOINT_DIR = "checkpoints"
DATA_PATH      = "shakespeare.txt"

# Data
def download_shakespeare():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    if not os.path.exists(DATA_PATH):
        print("Downloading Tiny Shakespeare...")
        text = requests.get(url).text
        with open(DATA_PATH, "w") as f:
            f.write(text)
    with open(DATA_PATH) as f:
        return f.read()


class ShakespeareDataset(Dataset):
    def __init__(self, text: str, tokenizer, seq_len: int):
        ids = tokenizer.encode(text)
        self.examples = [
            torch.tensor(ids[i : i + seq_len + 1], dtype=torch.long)
            for i in range(0, len(ids) - seq_len, seq_len)
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        chunk = self.examples[idx]
        return chunk[:-1], chunk[1:]


# Train
def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print(f"Using device: {DEVICE}")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    text    = download_shakespeare()
    dataset = ShakespeareDataset(text, tokenizer, SEQ_LEN)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=(DEVICE == "cuda"),
        num_workers=2,
    )

    # Model
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID)
    model = model.to(DEVICE)


    optimizer    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    total_steps  = math.ceil(len(loader) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_amp = DEVICE == "cuda"
    scaler  = torch.amp.GradScaler(enabled=use_amp)

    global_step = 0
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for step, (input_ids, labels) in enumerate(loop):
            input_ids = input_ids.to(DEVICE, non_blocking=True)
            labels    = labels.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(device_type=DEVICE, enabled=use_amp):
                # outputs = model(input_ids=input_ids, labels=labels)
                attention_mask = torch.ones_like(input_ids)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss    = outputs.loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                loop.set_postfix(
                    loss=f"{loss.item() * GRAD_ACCUM:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

                if global_step % SAVE_EVERY == 0:
                    ckpt = os.path.join(CHECKPOINT_DIR, f"step_{global_step}")
                    model.save_pretrained(ckpt)
                    tokenizer.save_pretrained(ckpt)
                    print(f"\n✓ Checkpoint saved → {ckpt}")

    # ── Final save ──
    final = os.path.join(CHECKPOINT_DIR, "final2")
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    print(f"\n✓ Training complete. Model saved → {final}")


# def generate(prompt="ROMEO:", max_new_tokens=200):
#     tokenizer = GPT2Tokenizer.from_pretrained(f"{CHECKPOINT_DIR}/final")
#     model     = GPT2LMHeadModel.from_pretrained(f"{CHECKPOINT_DIR}/final").to(DEVICE)
#     model.eval()

#     ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
#     with torch.no_grad():
#         out = model.generate(
#             ids,
#             max_new_tokens=max_new_tokens,
#             do_sample=True,
#             temperature=0.8,
#             top_k=50,
#             pad_token_id=tokenizer.eos_token_id,  # suppresses warning
#         )
#     print(tokenizer.decode(out[0]))
def generate(prompt="ROMEO:", max_new_tokens=200):
    tokenizer = GPT2Tokenizer.from_pretrained(f"{CHECKPOINT_DIR}/final2")
    tokenizer.pad_token = tokenizer.eos_token 

    model = GPT2LMHeadModel.from_pretrained(f"{CHECKPOINT_DIR}/final2").to(DEVICE)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )

    generated_ids = out[0][inputs["input_ids"].shape[-1]:]
    print(prompt + tokenizer.decode(generated_ids, skip_special_tokens=True))


if __name__ == "__main__":
    train()
    generate("MARCIUS: He that will give good")