import torch
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    GPT2Config
)


MODEL_PATH = "checkpoints/final_from_scratch2"
# MODEL_PATH = "gpt2"
DEFAULT_CONFIG = GPT2Config()
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

def generate(prompt="ROMEO:", max_new_tokens=200):
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH).to(DEVICE)
    # model = GPT2LMHeadModel._from_config(DEFAULT_CONFIG).to(DEVICE)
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


generate("First Senator:")