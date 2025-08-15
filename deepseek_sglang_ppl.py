import os
import torch
os.environ['DATASETS_DISABLE_AUDIO'] = '1'
import datasets
from transformers import AutoTokenizer
import sglang as sgl

def get_wikitext2_chunks(model_path, seqlen=2048):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    testdata = datasets.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(testdata["text"])
    input_ids = tokenizer(full_text, return_tensors="pt").input_ids[0]
    nsamples = input_ids.numel() // seqlen
    chunks = [input_ids[i*seqlen:(i+1)*seqlen] for i in range(nsamples)]
    return chunks, tokenizer

def compute_ppl_sglang(llm, tokenizer, chunks, seqlen=2048):
    total_nll, total_tokens = 0.0, 0
    print(f"Processing (len(chunks)) chunks...")
    for i, chunk in enumerate(chunks):
        if i % 10 == 0:
            print(f"Processing chunk {i+1}/{len(chunks)}")
        prompt_token_ids = chunk.tolist()
        # SGLang 支持 input_ids 直接推理
        outputs = llm.generate(
            input_ids=[prompt_token_ids],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 0,
                "return_logprob": True,
                "logprob_start_len": 0,  # 从头统计 logprob
            }
        )
        # logprobs 在 meta_info 里
        meta_info = outputs[0].get("meta_info", {})
        input_token_logprobs = meta_info.get("input_token_logprobs", None)
        if input_token_logprobs is None:
            print(f"Warning: No logprobs for chunk {i}")
            continue
        logprob_sum = sum(input_token_logprobs)
        count = len(input_token_logprobs)
        if count > 0:
            total_nll += -logprob_sum
            total_tokens += count
        else:
            print(f"Warning: No valid logprobs in chunk {i}")
    if total_tokens == 0:
        print("Error: No tokens processed successfully")
        return float('inf')
    avg_nll = total_nll / total_tokens
    ppl = torch.exp(torch.tensor(avg_nll)).item()
    print(f"Total tokens: {total_tokens}")
    print(f"Average NLL: {avg_nll:.4f}")
    return ppl

def main():
    model_path = "/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/deepseek-ai/DeepSeek-R1/main"
    seqlen = 2048
    print("Loading data...")
    chunks, tokenizer = get_wikitext2_chunks(model_path, seqlen=seqlen)
    print(f"Loaded {len(chunks)} chunks of length {seqlen}")
    print("Loading model...")
    llm = sgl.Engine(model_path=model_path)
    print("Model loaded successfully!")
    print("Computing perplexity...")
    ppl = compute_ppl_sglang(llm, tokenizer, chunks, seqlen=seqlen)
    print(f"SGLang PPL on WikiText2: {ppl:.4f}")

if __name__ == "__main__":
    main()
