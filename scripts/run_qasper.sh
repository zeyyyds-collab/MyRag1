#!/bin/bash

# ==========================================
# 1. 环境变量配置 (本地大模型)
# ==========================================
export CUDA_VISIBLE_DEVICES=6
export OPENAI_BASE_URL="http://localhost:8008/v1"
# 告诉项目：不要用 GPT-4，用我刚才启动的这个 "local-model"
export MODEL_NAME="local-model"
# 鉴权随便填，本地不需要
export OPENAI_API_KEY="EMPTY"

# ==========================================
# 2. RAG 参数配置
# ==========================================
SPACY_MODEL="en_core_sci_scibert"
# SPACY_MODEL="en_core_web_trf"
EMBEDDING_MODEL="model/all-mpnet-base-v2"

# 【修改点 1】：这里不再填具体的论文号，而是填 qasper 数据集的总目录
BASE_DATASET_DIR="dataset/qasper/chunk_output"  

LLM_MODEL="local-model"
# MAX_WORKERS=16  #默认
MAX_WORKERS=4
MAX_ITERATION=3
PASSAGE_RATIO=0.05
THRESHOLD=0.4
TOP_K_SENTENCE=1

# ==========================================
# 3. 执行批量测试脚本
# ==========================================
# 【修改点 2】：调用 run_qasper_batch.py，并将参数名改为 --base_dataset_dir
python run_qasper_batch.py \
    --spacy_model ${SPACY_MODEL} \
    --embedding_model ${EMBEDDING_MODEL} \
    --base_dataset_dir ${BASE_DATASET_DIR} \
    --llm_model ${LLM_MODEL} \
    --max_workers ${MAX_WORKERS} \
    --max_iterations ${MAX_ITERATION} \
    --iteration_threshold ${THRESHOLD} \
    --passage_ratio ${PASSAGE_RATIO} \
    --top_k_sentence ${TOP_K_SENTENCE}