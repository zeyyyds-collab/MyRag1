# cd /mnt/data/lyzhuang/linear-rag

# medical
# SPACY_MODEL="en_core_sci_scibert"
# EMBEDDING_MODEL="model/all-mpnet-base-v2"
# DATASET="medical"
# LLM_MODEL="gpt-4o-mini"
# MAX_WORKERS=16
# MAX_ITERATION=3
# PASSAGE_RATIO=1.5
# THRESHOLD=0.5
# TOP_K_SENTENCE=1

# musique
# SPACY_MODEL="en_core_web_trf"
# EMBEDDING_MODEL="model/all-mpnet-base-v2"
# DATASET="musique"
# LLM_MODEL="gpt-4o-mini"
# MAX_WORKERS=16
# MAX_ITERATION=5
# PASSAGE_RATIO=2.0
# THRESHOLD=0.1
# TOP_K_SENTENCE=4

# 2wikimultihop
# SPACY_MODEL="en_core_web_trf"
# EMBEDDING_MODEL="model/all-mpnet-base-v2"
# DATASET="2wikimultihop"
# LLM_MODEL="gpt-4o-mini"
# MAX_WORKERS=16
# MAX_ITERATION=3
# PASSAGE_RATIO=0.05
# THRESHOLD=0.4
# TOP_K_SENTENCE=1

# hotpotqa
# SPACY_MODEL="en_core_web_trf"
# EMBEDDING_MODEL="model/all-mpnet-base-v2"
# DATASET="hotpotqa"
# LLM_MODEL="gpt-4o-mini"
# MAX_WORKERS=16
# MAX_ITERATION=3
# PASSAGE_RATIO=0.05
# THRESHOLD=0.4
# TOP_K_SENTENCE=1

# #test
# SPACY_MODEL="en_core_web_trf"
# EMBEDDING_MODEL="model/all-mpnet-base-v2"
# DATASET="2wikimultihop"
# LLM_MODEL="deepseek-chat"
# MAX_WORKERS=16
# MAX_ITERATION=3
# PASSAGE_RATIO=0.05
# THRESHOLD=0.4
# TOP_K_SENTENCE=1



export CUDA_VISIBLE_DEVICES=6
export OPENAI_BASE_URL="http://localhost:8008/v1"
# 告诉项目：不要用 GPT-4，用我刚才启动的这个 "local-model"
export MODEL_NAME="local-model"
# 鉴权随便填，本地不需要
export OPENAI_API_KEY="EMPTY"
#test  
SPACY_MODEL="en_core_sci_scibert"
# SPACY_MODEL="en_core_web_trf"
EMBEDDING_MODEL="model/all-mpnet-base-v2"
DADATASET_DIR="qasper"
DATASET="1910.01363"  #2311.16502v3  test  1910.01363
LLM_MODEL="local-model"
# MAX_WORKERS=16  #默认
MAX_WORKERS=4
MAX_ITERATION=3
PASSAGE_RATIO=0.05
THRESHOLD=0.4
TOP_K_SENTENCE=1



python run.py \
    --spacy_model ${SPACY_MODEL} \
    --embedding_model ${EMBEDDING_MODEL} \
    --dataset_name ${DATASET} \
    --llm_model ${LLM_MODEL} \
    --max_workers ${MAX_WORKERS} \
    --max_iterations ${MAX_ITERATION} \
    --iteration_threshold ${THRESHOLD} \
    --passage_ratio ${PASSAGE_RATIO} \
    --top_k_sentence ${TOP_K_SENTENCE} \
    --dataset_dir ${DADATASET_DIR}
    
