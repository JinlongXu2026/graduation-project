#!/bin/bash
# 功能：自动筛选4张可用GPU的物理编号，仅输出编号（逗号分隔）
# 适配：集群选4卡提交任务的场景

# 第一步：检查GPU环境
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: 非GPU环境"
    exit 1
fi

# 第二步：筛选所有可用GPU物理编号（显存<10%，利用率<5%）
available_gpus=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits | awk -F ',' '
    {
        mem_usage = ($2/$3)*100;
        if (mem_usage < 10 && $4 < 5) print $1;
    }')

# 第三步：取前4个可用GPU编号（匹配你选的4卡）
selected_gpus=$(echo "$available_gpus" | head -n 4 | tr '\n' ',' | sed 's/,$//')

# 第四步：校验并输出
if [ $(echo "$available_gpus" | wc -l) -lt 4 ]; then
    echo "ERROR: 可用GPU不足4张（仅找到$(echo "$available_gpus" | wc -l)张）"
    exit 1
else
    echo "$selected_gpus"  # 仅输出4个物理编号，比如：0,1,2,3
fi