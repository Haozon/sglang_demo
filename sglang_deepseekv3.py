#!/usr/bin/env python3
import sglang as sgl
from sglang import function, user, assistant, gen, set_default_backend

# 模型路径
MODEL_PATH = "/mnt/hdfs/zw04mlnn01/gpu_checkpoint/zhanghao331/SuperExpert/DeepSeek-R1/main-cp" 
def setup_engine():
    """初始化推理引擎 - 使用 FP8 精度"""
    print("正在初始化 DeepSeek-R1 推理引擎 (FP8)...")
    engine = sgl.Engine(
        model_path=MODEL_PATH,
        tp_size=8,  # 张量并行度
        trust_remote_code=True,
        dtype="fp8",  # 使用 FP8 精度
        max_total_tokens=16384,
        # FP8 相关配置
        quantization="fp8",
        kv_cache_dtype="fp8",
    )
    set_default_backend(engine)
    print("引擎初始化完成 (FP8)！")
    return engine

@sgl.function
def chat(s, prompt):
    """简单对话函数"""
    s += user(prompt)
    s += assistant(gen("response", max_tokens=1024, temperature=0.7))

def main():
    # 初始化引擎
    engine = setup_engine()
    
    try:
        # 测试问题
        question = "请解释一下什么是人工智能？"
        
        print(f"\n问题: {question}")
        print("正在生成回答...")
        
        # 推理
        state = chat.run(prompt=question)
        
        print(f"\n回答: {state['response']}")
        
    except Exception as e:
        print(f"推理出错: {e}")
    
    finally:
        # 关闭引擎
        engine.shutdown()
        print("\n引擎已关闭")

if __name__ == "__main__":
    main()