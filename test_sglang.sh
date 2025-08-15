unset http_proxy
unset https_proxy

# 设置环境变量
export EPS_HOME=/home/eps/
# export EPSILON_HOME=/home/fluentllm/
export EPSILON_HOME=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-friday-llm/zhanghao331/workdir/business/fluentllm/

export PYTHONPATH=${EPS_HOME}/python/:$PYTHONPATH
export PYTHONPATH=${EPSILON_HOME}/python:${PYTHONPATH}

# 这一步需要 cd 到目录 /home/FlashMLA/build/ 中确认 lib.linux-x86_64-cpython-39 文件路径是否正确
# 不同 python 环境会有所不同
export PYTHONPATH=/home/FlashMLA/build/lib.linux-x86_64-cpython-39/:$PYTHONPATH
export LD_PRELOAD=/usr/lib64/libcuda.so
export TRITON_DISABLE_JIT=1

python3 test_sglang.py