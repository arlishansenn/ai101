import torch

trained_model = trainer.model
trained_model.eval()
trained_model.config.use_cache = True
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]

for label, think_flag, max_tok in [
    ("测试 A：直答模式 (/no_think)", False, 150),
    ("测试 B：思考模式 (/think)", True, 300),
]:
    print(f"\n{'=' * 18} {label} {'=' * 18}", flush=True)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=think_flag
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(trained_model.device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        out = trained_model.generate(
            **inputs,
            max_new_tokens=max_tok,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = out[0][inputs["input_ids"].shape[1]:]
    print(tokenizer.decode(generated_ids, skip_special_tokens=False), flush=True)
