unset http_proxy
unset https_proxy

source /opt/rh/devtoolset-11/enable

# 设置环境变量
export EPS_HOME=/home/eps/
export EPSILON_HOME=/home/fluentllm/

export PYTHONPATH=${EPS_HOME}/python/:$PYTHONPATH
export PYTHONPATH=${EPSILON_HOME}/python:${PYTHONPATH}
# 这一步需要 cd 到目录 /home/FlashMLA/build/ 中确认 lib.linux-x86_64-cpython-39 文件路径是否正确
# 不同 python 环境会有所不同
export PYTHONPATH=/home/FlashMLA/build/lib.linux-x86_64-cpython-39/:$PYTHONPATH
export LD_PRELOAD=/usr/lib64/libcuda.so

ps -axu | grep "python3 -m sglang.launch_server" | awk '{ print $2 }' | xargs kill -9
ps -axu | grep "sglang::" | awk '{ print $2 }' | xargs kill -9

# 启动多机进程
# 核心参数解释
# 			--mem-fraction-static 0.85 \						4 台 H800 * 8 下的合理值，无需修改
#       --max-running-requests 2240 \						最大 total_batch 个数 2240，当前设置为 dp16，tp2，因此每张卡分配 2240/16=140 个 batch
#       --nnodes 4 \														机器数量，4 台
#       --node-rank 0 \                   			当前节点，0 为主节点，其余节点依次设置为 1，2，3... 
#       --dist-init-addr 10.245.82.103:3000 \   10.245.82.103 为节点 0 即主节点的 ip ，可在主节点上通过 hostname -i 命令查看，每台机器需要保证一致
#       --port 8080 \													  端口号，用于发送请求，可手动更换，但每台机器需要保证一致
# 			--context-length 32768 \                最大上下文长度，需要与模型路径中的 confi.json 中的 "max_position_embeddings" 参数对齐
# 			--dense-parallel-strategy rep \         模型 dense 层的切分方式，可选 rep、combine。combine 模式对齐 attn 层的切分方式，这个 demo 里为 dp16，tp2；rep 模式为纯 dp 模式
python3 -m sglang.launch_server \
			--model-path /mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/deepseek-ai/DeepSeek-R1/main \
      --trust-remote-code \
      --mem-fraction-static 0.85 \
      --max-running-requests 2240 \
      --schedule-conservativeness 3 \
      --nnodes 4 \
      --node-rank 0 \
      --chunked-prefill-size 1024 \
      --max-prefill-tokens 8192 \
      --dist-init-addr 10.245.82.103:3000 \
      --port 8080 \
      --context-length 32768 \
      --nprocs-per-node 8 \
      --attn-tp-size 2 \
     	--dp-size 16 \
     	--dense-parallel-strategy rep \
     	--host 0.0.0.0 \
     	--enable-metrics \
     	--log-requests \
     	--show-time-cost \
     	--log-level debug \
     	--disable-radix-cache \
     	--cuda-graph-bs 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16