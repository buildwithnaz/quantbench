
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    device_map="cuda",
    low_cpu_mem_usage=True,
)

model.eval()

prompt = "Explain how quantization reduces memory usage in large language models."

messages = [
    {"role": "user", "content": prompt}
]

input_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

print("\nGenerating response...")

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)

print("\n========== QUANTBENCH SMOKE TEST ==========")
print("Model:", MODEL_ID)
print("Precision: FP16")
print("Device:", next(model.parameters()).device)
print("Generated tokens:", generated_tokens)
print("Generation time:", round(elapsed, 3), "seconds")
print("Generation throughput:", round(generated_tokens / elapsed, 2), "tokens/sec")
print("Peak GPU memory:", round(torch.cuda.max_memory_allocated() / 1024**2, 2), "MB")
print("\nResponse:\n", response)
print("\nInference successful:", generated_tokens > 0)
