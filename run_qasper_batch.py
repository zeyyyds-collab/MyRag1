import argparse
import json
import os
import warnings
from datetime import datetime
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

from src.config import LinearRAGConfig
from src.LinearRAG import LinearRAG
from src.evaluate_qasper import EvaluatorQasper  # 引入我们上一版写好的 Qasper 专用评估器
from src.utils import LLM_Model
from src.utils import setup_logging

os.environ["CUDA_VISIBLE_DEVICES"] = "6"
warnings.filterwarnings('ignore')

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spacy_model", type=str, default="en_core_web_trf", help="The spacy model to use")
    parser.add_argument("--embedding_model", type=str, default="model/all-mpnet-base-v2", help="The path of embedding model to use")
    # 修改 1：新增 base_dataset_dir，指向包含众多子文件夹的根目录
    parser.add_argument("--base_dataset_dir", type=str, default="dataset/qasper", help="The base directory containing paper subfolders")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="The LLM model to use")
    parser.add_argument("--max_workers", type=int, default=16, help="The max number of workers to use")
    parser.add_argument("--max_iterations", type=int, default=3, help="The max number of iterations to use")
    parser.add_argument("--iteration_threshold", type=float, default=0.4, help="The threshold for iteration")
    parser.add_argument("--passage_ratio", type=float, default=2, help="The ratio for passage")
    parser.add_argument("--top_k_sentence", type=int, default=3, help="The top k sentence to use")
    parser.add_argument("--use_vectorized_retrieval", action="store_false", help="Use vectorized matrix-based retrieval instead of BFS iteration")
    return parser.parse_args()

def load_paper_dataset(paper_dir): 
    """加载单篇论文的数据"""
    questions_path = os.path.join(paper_dir, "questions.json")
    chunks_path = os.path.join(paper_dir, "chunks.json")
    
    # 防御性检查，跳过不包含这两个文件的非论文文件夹
    if not os.path.exists(questions_path) or not os.path.exists(chunks_path):
        return None, None
        
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    return questions, chunks

def load_embedding_model(embedding_model_path):
    embedding_model = SentenceTransformer(embedding_model_path, device="cuda")
    return embedding_model

def main():
    time = datetime.now()
    time_str = time.strftime("%Y-%m-%d_%H-%M-%S")
    args = parse_arguments()
    
    # 为这批测试创建一个总的输出目录
    global_results_dir = f"results/qasper_batch/{time_str}"
    os.makedirs(global_results_dir, exist_ok=True)
    setup_logging(os.path.join(global_results_dir, "log.txt"))
    
    embedding_model = load_embedding_model(args.embedding_model)
    llm_model = LLM_Model(args.llm_model)
    
    # 获取所有的论文文件夹路径 (例如 dataset/qasper/1910.01363)
    paper_folders = [f.path for f in os.scandir(args.base_dataset_dir) if f.is_dir()]
    print(f"Found {len(paper_folders)} papers to process in {args.base_dataset_dir}.")
    
    all_dataset_predictions = []  # 用于收集所有论文的所有题目预测结果
    
    # ==========================================
    # 阶段 1：按篇建图与检索生成 (Paper by Paper)
    # ==========================================
    for idx, paper_dir in enumerate(paper_folders):
        paper_id = os.path.basename(paper_dir)
        print(f"\n[{idx+1}/{len(paper_folders)}] Processing paper: {paper_id}")
        
        questions, chunks = load_paper_dataset(paper_dir)
        if not questions or not chunks:
            print(f"  Skipping {paper_id}: missing questions.json or chunks.json")
            continue
            
        # 【关键隔离】：动态修改 dataset_name，如 "qasper/1910.01363"
        # 这样 LinearRAG 内部的 working_dir 就会保存到 ./import/qasper/1910.01363/，保证各论文互不干扰
        paper_dataset_name = f"qasper/{paper_id}"
        
        config = LinearRAGConfig(
            dataset_name=paper_dataset_name,
            embedding_model=embedding_model,
            spacy_model=args.spacy_model,
            max_workers=args.max_workers,
            llm_model=llm_model,
            max_iterations=args.max_iterations,
            iteration_threshold=args.iteration_threshold,
            passage_ratio=args.passage_ratio,
            top_k_sentence=args.top_k_sentence,
            use_vectorized_retrieval=args.use_vectorized_retrieval
        )
        
        # 每次循环都实例化一个新的 RAG 对象，确保图和内存完全清空重置
        rag_model = LinearRAG(global_config=config)
        
        try:
            # 1. 为这篇特定论文构建独立的图索引和向量库
            print(f"  -> Indexing...")
            rag_model.index(chunks)
            
            # 2. 为这篇论文回答问题
            print(f"  -> Reasoning...")
            paper_predictions = rag_model.qa(questions)
            
            # (可选) 将这篇论文的独立结果备份存下来，方便排查 debug
            paper_result_dir = os.path.join(global_results_dir, "papers", paper_id)
            os.makedirs(paper_result_dir, exist_ok=True)
            with open(os.path.join(paper_result_dir, "predictions.json"), "w", encoding="utf-8") as f:
                json.dump(paper_predictions, f, ensure_ascii=False, indent=4)
                
            # 3. 追加到全局结果池中
            all_dataset_predictions.extend(paper_predictions)
            
        except Exception as e:
            print(f"  [ERROR] Failed to process {paper_id}: {e}")
            
        # 显式释放内存，防止在处理几百篇论文时爆内存
        del rag_model
        
    # ==========================================
    # 阶段 2：全局汇总与 Qasper 规则评测
    # ==========================================
    print("\n===========================================")
    print(f"All papers processed. Total queries collected: {len(all_dataset_predictions)}")
    print("Starting global LLM evaluation...")
    
    # 1. 保存全局拉通后的预测 JSON
    global_pred_path = os.path.join(global_results_dir, "global_predictions.json")
    with open(global_pred_path, "w", encoding="utf-8") as f:
        json.dump(all_dataset_predictions, f, ensure_ascii=False, indent=4)
        
    # 2. 传入 Qasper 评估器进行大模型提纯和统一算分
    evaluator = EvaluatorQasper(
        predictions_path=global_pred_path,
        llm_model=llm_model
    )
    evaluator.evaluate(max_workers=args.max_workers)
    
    print(f"\nBatch processing complete. Global results saved in {global_results_dir}")

if __name__ == "__main__":
    main()