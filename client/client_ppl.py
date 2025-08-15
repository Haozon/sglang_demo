import os
import torch
import requests
from transformers import AutoTokenizer
from datasets import load_from_disk

MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-hdpmlpserving/LLMs/LLMs_HF/llama-2-7b"
DATASET_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-hdpmlpserving/LLMs/LLMs_data/wikitext2"

def get_wikitext2_chunks(model_path, dataset_path, seqlen=2048):
    """从本地加载WikiText-2数据集并分割成指定长度的序列
    
    参数:
        model_path (str): 模型路径，用于加载tokenizer
        dataset_path (str): 本地数据集路径
        seqlen (int): 每个序列的长度，默认为2047（为生成token留出空间）
        
    返回:
        chunks (list): 分割后的token ID序列列表
        tokenizer: 加载的tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    try:
        dataset = load_from_disk(dataset_path)
        test_data = dataset['test']
    except Exception as e:
        raise ValueError(f"Failed to load dataset from {dataset_path}: {e}")
    
    full_text = "\n\n".join(test_data['text'])
    input_ids = tokenizer(full_text, return_tensors="pt").input_ids[0]
    
    nsamples = input_ids.numel() // seqlen
    chunks = [input_ids[i*seqlen:(i+1)*seqlen] for i in range(nsamples)]
    
    return chunks, tokenizer

def compute_ppl_sglang(tokenizer, chunks, seqlen=2047, port=8080):
    """通过SGLang服务计算困惑度"""
    total_nll, total_tokens = 0.0, 0
    failed_chunks = 0
    
    for i, chunk in enumerate(chunks):
        if i % 10 == 0:
            print(f"Processing chunk {i+1}/{len(chunks)}")
            
        input_ids = chunk.tolist()
        
        payload = {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 1,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": 0,
        }
        
        try:
            response = requests.post(f"http://localhost:{port}/generate", json=payload)
            res = response.json()
            
            if "error" in res:
                print(f"Chunk {i}: API Error - {res['error']['message']}")
                failed_chunks += 1
                continue
                
            if not isinstance(res, dict):
                print(f"Chunk {i}: Invalid response format - not a dictionary")
                failed_chunks += 1
                continue
                
            if "meta_info" not in res:
                print(f"Chunk {i}: 'meta_info' not found in response")
                failed_chunks += 1
                continue
                
            if "input_token_logprobs" not in res["meta_info"]:
                print(f"Chunk {i}: 'input_token_logprobs' not found in meta_info")
                failed_chunks += 1
                continue

            logprobs = res["meta_info"]["input_token_logprobs"]
            # 确保logprobs是数字列表
            if not isinstance(logprobs, list):
                print(f"Chunk {i}: logprobs is not a list")
                failed_chunks += 1
                continue
                
            # 跳过第一个token的logprob并过滤无效值
            valid_logprobs = []
            for idx, lp in enumerate(logprobs[1:] if len(logprobs) > 1 else []):
                if not isinstance(lp[0], (int, float)):
                    print(f"Chunk {i}: Invalid logprob at position {idx}: {lp}")
                    continue
                valid_logprobs.append(float(lp[0]))
            
            if not valid_logprobs:
                print(f"Chunk {i}: No valid logprobs")
                failed_chunks += 1
                continue
                
            total_nll += -sum(valid_logprobs)
            total_tokens += len(valid_logprobs)
            
        except requests.exceptions.RequestException as e:
            print(f"Chunk {i}: Request failed - {str(e)}")
            failed_chunks += 1
        except Exception as e:
            print(f"Chunk {i}: Unexpected error - {str(e)}")
            failed_chunks += 1
    
    if failed_chunks > 0:
        print(f"Warning: {failed_chunks} chunks failed to process")
        
    if total_tokens == 0:
        print("Error: No tokens processed successfully")
        return float('inf')
        
    avg_nll = total_nll / total_tokens
    ppl = torch.exp(torch.tensor(avg_nll)).item()
    
    print(f"\nStatistics:")
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Failed chunks: {failed_chunks}")
    print(f"Successfully processed tokens: {total_tokens}")
    print(f"Average negative log-likelihood: {avg_nll:.4f}")
    return ppl



def main():
    seqlen = 2048  # 减少1个token为生成留出空间
    port = 8080
    
    print("Loading data from local files...")
    chunks, tokenizer = get_wikitext2_chunks(MODEL_PATH, DATASET_PATH, seqlen=seqlen)
    print(f"Loaded {len(chunks)} chunks of length {seqlen}")
    
    print("\nComputing perplexity via SGLang service...")
    ppl = compute_ppl_sglang(tokenizer, chunks, seqlen=seqlen, port=port)
    print(f"\nFinal PPL on WikiText2: {ppl:.4f}")

if __name__ == "__main__":
    main()