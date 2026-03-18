import base64

from src.embedding_store import EmbeddingStore
from src.utils import min_max_normalize
import os
import json
from collections import defaultdict
import numpy as np
import math
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from src.ner_o import SpacyNER
from src.ner import GlinerNER


import igraph as ig
import re
import logging
import torch
logger = logging.getLogger(__name__)


class LinearRAG:
    def __init__(self, global_config):
        self.config = global_config
        logger.info(f"Initializing LinearRAG with config: {self.config}")
        retrieval_method = "Vectorized Matrix-based" if self.config.use_vectorized_retrieval else "BFS Iteration"
        logger.info(f"Using retrieval method: {retrieval_method}")
        
        # Setup device for GPU acceleration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.config.use_vectorized_retrieval:
            logger.info(f"Using device: {self.device} for vectorized retrieval")
        
        self.dataset_name = global_config.dataset_name
        self.load_embedding_store()
        self.llm_model = self.config.llm_model
        # self.spacy_ner = GlinerNER(model_name="urchade/gliner_large", threshold=0.2)
        self.spacy_ner = SpacyNER(self.config.spacy_model)
        self.graph = ig.Graph(directed=False)

        #修改1： 需要一个变量来保存passage的hashid与其元数据之间的 
        self.passage_metadata = {}

    def load_embedding_store(self):
        self.passage_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "passage_embedding.parquet"), batch_size=self.config.batch_size, namespace="passage")
        self.entity_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "entity_embedding.parquet"), batch_size=self.config.batch_size, namespace="entity")
        self.sentence_embedding_store = EmbeddingStore(self.config.embedding_model, db_filename=os.path.join(self.config.working_dir,self.dataset_name, "sentence_embedding.parquet"), batch_size=self.config.batch_size, namespace="sentence")

    def load_existing_data(self,passage_hash_ids):
        # 导入已经存在的数据
        self.ner_results_path = os.path.join(self.config.working_dir,self.dataset_name, "ner_results.json")
        # 存在ner_results.json这个文件，内容包括了passage_hash_id_to_entities的映射
        if os.path.exists(self.ner_results_path):
            existing_ner_reuslts = json.load(open(self.ner_results_path))
            # 获取已经存在的passage_hash_id_to_entities和sentence_hash_id_to_entities
            existing_passage_hash_id_to_entities = existing_ner_reuslts["passage_hash_id_to_entities"]
            existing_sentence_to_entities = existing_ner_reuslts["sentence_to_entities"]
            # 获取已经存在的passage_hash_ids
            existing_passage_hash_ids = set(existing_passage_hash_id_to_entities.keys())
            # 获取新的passage_hash_ids
            new_passage_hash_ids = set(passage_hash_ids) - existing_passage_hash_ids
            return existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_ids
        else:
            return {}, {}, passage_hash_ids


    # def qa(self, questions):
    #     """
    #     执行问答任务，基于检索到的 passages 生成问题的答案。

    #     参数:
    #         questions: 输入的问题列表或相关数据结构。

    #     返回:
    #         retrieval_results: 包含原始检索信息及生成答案的结果列表。
    #     """
    #     # 检索与问题相关的文本段落
    #     retrieval_results = self.retrieve(questions)
    #     system_prompt = f"""As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations."""
    #     all_messages = []
    #     # 构建用于大模型推理的消息列表，包含系统指令和用户输入
    #     for retrieval_result in retrieval_results:
    #         question = retrieval_result["question"]
    #         sorted_passage = retrieval_result["sorted_passage"]
    #         prompt_user = """"""
    #         for passage in sorted_passage:
    #             prompt_user += f"{passage}\n"
    #         prompt_user += f"Question: {question}\n Thought: "
    #         messages = [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": prompt_user}
    #         ]
    #         all_messages.append(messages)
    #     # 使用线程池并行调用大模型进行推理，并显示进度条
    #     with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
    #         all_qa_results = list(tqdm(
    #             executor.map(self.llm_model.infer, all_messages),
    #             total=len(all_messages),
    #             desc="QA Reading (Parallel)"
    #         ))

    #     # 解析模型输出，提取"Answer:"后的内容作为预测答案
    #     for qa_result,question_info in zip(all_qa_results,retrieval_results):
    #         try:
    #             pred_ans = qa_result.split('Answer:')[1].strip()
    #         except:
    #             pred_ans = qa_result
    #         question_info["pred_answer"] = pred_ans
    #     return retrieval_results


    # def qa(self, questions):
    #     import base64
    #     import os
    #     import re
    #     import mimetypes
    #     from concurrent.futures import ThreadPoolExecutor, as_completed
    #     from tqdm import tqdm

    #     # 1. 获取检索结果
    #     retrieval_results = self.retrieve(questions)

    #     system_prompt = """You are a multimodal academic assistant. You will receive:
    # - Text passages (with optional captions)
    # - Original images/tables, each labeled as [Image N] in the text.

    # Your task: Answer the user's question **strictly based on the provided text and visual evidence**.

    # Instructions:
    # 1. For each [Image N], examine its visual content carefully.
    # - If it's a table, **extract exact numbers and cell values**; report them precisely.
    # - If it's a chart/graph, describe trends, peaks, troughs, and comparisons with specific values.
    # 2. **Distinguish between the model's own training data and data mentioned for comparison** – answer only what the study actually used.
    # 3. If the answer involves a specific metric (e.g., accuracy, F1 score, data size), **include that numerical value** in your answer.
    # 4. Integrate information from both text and images to form a coherent answer.
    # 5. If the evidence does not contain the answer, state "The provided context does not contain the answer."
    # 6. Show your reasoning briefly, then conclude with **"Answer: "** followed by the final answer.

    # Example:
    # Context: [Image 1 shows a bar chart of sales by month: Jan=100, Feb=120, Mar=90.] Text says "Marketing spend increased in Feb."
    # Question: What happened to sales in Feb?
    # Reasoning: The chart shows sales in Feb were 120, higher than Jan. The text attributes this to increased marketing spend. Therefore, sales increased.
    # Answer: Sales increased in February to 120, likely due to higher marketing spend.

    # Now proceed with the actual context and question."""

    #     all_messages = []
    #     max_images_per_request = getattr(self.config, 'max_images_per_request', 5)  

    #     for retrieval_result in retrieval_results:
    #         question = retrieval_result["question"]
    #         sorted_passage = retrieval_result["sorted_passage"]

    #         user_content = []
    #         text_context = "Here is the retrieved context from the document:\n\n"
    #         image_counter = 0  

    #         for idx, passage in enumerate(sorted_passage):
    #             p_type = passage.get("type", "text")
    #             p_text = passage.get("text", "")
    #             p_caption = passage.get("caption", "")
    #             modal_path = passage.get("modal_path")

    #             text_context += f"--- Context {idx + 1} ({p_type}) ---\n"
    #             if p_caption:
    #                 text_context += f"Caption: {p_caption}\n"
    #             text_context += f"Content/Summary: {p_text}\n"

    #             if p_type in ["image", "table"] and modal_path and os.path.exists(modal_path):
    #                 image_counter += 1
    #                 text_context += f"[Image {image_counter} is attached below for visual analysis.]\n"

    #                 if image_counter <= max_images_per_request:
    #                     try:
    #                         mime_type, _ = mimetypes.guess_type(modal_path)
    #                         if mime_type is None:
    #                             mime_type = "image/png"  # 默认
    #                         with open(modal_path, "rb") as img_file:
    #                             b64_img = base64.b64encode(img_file.read()).decode('utf-8')
    #                         user_content.append({
    #                             "type": "image_url",
    #                             "image_url": {
    #                                 "url": f"data:{mime_type};base64,{b64_img}",
    #                                 "detail": "high"  # 高分辨率确保看清小字
    #                             }
    #                         })
    #                     except Exception as e:
    #                         print(f"  [警告] 无法加载图片 {modal_path}: {e}")
    #             else:
    #                 if p_type in ["image", "table"] and modal_path and not os.path.exists(modal_path):
    #                     print(f"  [警告] 找不到物理图片文件: {modal_path}")

    #         text_context += f"\nRemember: If the question asks for a specific number (e.g., accuracy, size), include that number in your answer.\n"
    #         text_context += f"\nQuestion: {question}\nThought: "
    #         user_content.insert(0, {"type": "text", "text": text_context})

    #         # 组装消息
    #         messages = [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": user_content}
    #         ]
    #         all_messages.append((messages, retrieval_result))  # 打包以便后续结果对应

    #     all_qa_results = [None] * len(all_messages)
    #     with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
    #         future_to_index = {
    #             executor.submit(self.llm_model.infer, msg): idx
    #             for idx, (msg, _) in enumerate(all_messages)
    #         }
    #         for future in tqdm(as_completed(future_to_index), total=len(future_to_index),
    #                         desc="Multimodal QA Reading"):
    #             idx = future_to_index[future]
    #             try:
    #                 result = future.result()
    #             except Exception as e:
    #                 result = f"Error during inference: {e}"
    #                 print(f"  [错误] 第 {idx} 个请求失败: {e}")
    #             all_qa_results[idx] = result

    #     for (_, retrieval_result), raw_output in zip(all_messages, all_qa_results):
    #         # 使用正则匹配最后一个 "Answer:" 后的内容
    #         match = re.search(r'Answer:\s*(.*?)(?:\n|$)', raw_output, re.DOTALL)
    #         if match:
    #             pred_ans = match.group(1).strip()
    #         else:
    #             pred_ans = raw_output.strip()  # 若没有则返回全部输出（一般不会发生）
    #         retrieval_result["pred_answer"] = pred_ans

    #     return retrieval_results
    

    def qa(self, questions):
            import base64
            import os
            import re
            import mimetypes
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from tqdm import tqdm

            # 1. 获取检索结果
            retrieval_results = self.retrieve(questions)

            # 【优化1】System Prompt 针对“表格为纯图片”强化视觉解析规则
            system_prompt = """You are a highly capable multimodal academic assistant. 
    You will receive interleaved text passages, captions, and images/tables from academic documents.

    Your task: Answer the user's question **strictly based on the provided evidence**.

    Instructions:
    1. Contextual Awareness: The images/tables are provided exactly after their respective descriptions or captions.
    2. Visual Analysis (CRITICAL): 
    - Tables are provided as image screenshots. Read the rows, columns, and headers systematically and carefully align them. Extract exact numbers/cell values precisely. Do not hallucinate numbers or mix up rows/columns.
    - Charts: Describe trends, peaks, troughs, and exact coordinates if visible.
    3. Distinction: Differentiate between the study's actual method/data and baseline/comparison data.
    4. Precision: If the answer involves specific metrics (e.g., accuracy=95.4%, size=2GB), include them.
    5. Missing Info: If the evidence does not contain the answer, state "The provided context does not contain the answer."
    6. Formatting: Show your reasoning step-by-step, then conclude with exactly "**Answer:** " followed by your concise final answer.
    """

            all_messages = []
            max_images_per_request = getattr(self.config, 'max_images_per_request', 5)  

            for retrieval_result in retrieval_results:
                question = retrieval_result["question"]
                sorted_passage = retrieval_result["sorted_passage"]

                user_content = [
                    {"type": "text", "text": "Here is the retrieved context from the document, presented in order:\n\n"}
                ]
                
                image_counter = 0  

                for idx, passage in enumerate(sorted_passage):
                    p_type = passage.get("type", "text")
                    p_text = passage.get("text", "")
                    p_caption = passage.get("caption", "")
                    modal_path = passage.get("modal_path")

                    # 组装当前段落的文本部分
                    chunk_text = f"--- Context {idx + 1} ({p_type.capitalize()}) ---\n"
                    if p_caption:
                        chunk_text += f"Caption: {p_caption}\n"
                    if p_text:
                        chunk_text += f"Content/Summary: {p_text}\n"
                    
                    # 【优化2】如果是图片/表格，给模型一个引导语，建立图文强关联
                    if p_type in ["image", "table"]:
                        chunk_text += f"[The image/screenshot for this {p_type} is attached immediately below for visual analysis.]\n"

                    user_content.append({"type": "text", "text": chunk_text})

                    # 插入对应的图片部分
                    if p_type in ["image", "table"] and modal_path:
                        if os.path.exists(modal_path):
                            if image_counter < max_images_per_request:
                                try:
                                    mime_type, _ = mimetypes.guess_type(modal_path)
                                    mime_type = mime_type or "image/png"
                                    
                                    with open(modal_path, "rb") as img_file:
                                        b64_img = base64.b64encode(img_file.read()).decode('utf-8')
                                    
                                    # 【关键保持】表格必须用 high，确保大模型对整张截图切片进行高精度 OCR
                                    detail_level = "high" if p_type == "table" else "auto"
                                    
                                    user_content.append({
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:{mime_type};base64,{b64_img}",
                                            "detail": detail_level
                                        }
                                    })
                                    image_counter += 1
                                except Exception as e:
                                    print(f"  [警告] 无法加载图片 {modal_path}: {e}")
                                    user_content.append({"type": "text", "text": f"[Error: Failed to load the screenshot for this {p_type}.]\n"})
                            else:
                                user_content.append({"type": "text", "text": f"[Image omitted due to maximum image limits. Rely on the caption above.]\n"})
                        else:
                            # 【优化3】图片物理丢失时，显式在 Prompt 中告诉大模型，防止模型去上一张图里瞎找
                            print(f"  [警告] 找不到物理图片文件: {modal_path}")
                            user_content.append({"type": "text", "text": f"[Warning: The screenshot for this {p_type} is physically missing from the dataset. You cannot see it.]\n"})

                # 在最后附带问题和 CoT 引导
                footer_text = f"\nQuestion: {question}\nLet's think step by step. Thought: "
                user_content.append({"type": "text", "text": footer_text})

                # 组装完整的 messages
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ]
                all_messages.append((messages, retrieval_result))

            # 并发请求部分 (保持不变)
            all_qa_results = [None] * len(all_messages)
            with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
                future_to_index = {
                    executor.submit(self.llm_model.infer, msg): idx
                    for idx, (msg, _) in enumerate(all_messages)
                }
                for future in tqdm(as_completed(future_to_index), total=len(future_to_index), desc="Multimodal QA Reading"):
                    idx = future_to_index[future]
                    try:
                        all_qa_results[idx] = future.result()
                    except Exception as e:
                        print(f"  [错误] 第 {idx} 个请求失败: {e}")
                        all_qa_results[idx] = "Answer: Error during generation."

            # 解析回答
            for (_, retrieval_result), raw_output in zip(all_messages, all_qa_results):
                        # 使用 re.findall 获取所有匹配项
                        # 注意去掉了 re.DOTALL，因为我们通常只希望提取 Answer: 这一行（或者做特定处理）
                        matches = re.findall(r'\*?\*?Answer:\*?\*?\s*(.*?)(?:\n|$)', raw_output, re.IGNORECASE)
                        
                        if matches:
                            # 永远只取列表中的最后一个匹配项，因为最终答案肯定在最后
                            pred_ans = matches[-1].strip()
                        else:
                            pred_ans = raw_output.strip() 
                            
                        retrieval_result["pred_answer"] = pred_ans
                        retrieval_result["raw_reasoning"] = raw_output

            return retrieval_results
    
    def retrieve(self, questions):
        ###TODO 这里有问题 修改3：【新增】：为了防止在独立的 QA 阶段运行时 self.passage_metadata 丢失
        # 我们需要在检索前确保 metadata 已经被加载到内存中
        import os, json 
        if not hasattr(self, 'passage_metadata') or not self.passage_metadata:
            metadata_path = os.path.join(self.config.working_dir, self.dataset_name, "passage_metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.passage_metadata = json.load(f)
            else:
                self.passage_metadata = {}
        ### 3 结束
        
        # 获取所有实体、段落、句子的hashid和嵌入向量
        self.entity_hash_ids = list(self.entity_embedding_store.hash_id_to_text.keys())
        self.entity_embeddings = np.array(self.entity_embedding_store.embeddings)
        self.passage_hash_ids = list(self.passage_embedding_store.hash_id_to_text.keys())
        self.passage_embeddings = np.array(self.passage_embedding_store.embeddings)
        self.sentence_hash_ids = list(self.sentence_embedding_store.hash_id_to_text.keys())
        self.sentence_embeddings = np.array(self.sentence_embedding_store.embeddings)
        # 图中节点索引以及节点（段落、实体）名称
        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}
        self.vertex_idx_to_node_name = {v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()}
        # 预计算稀疏邻接矩阵，用于向量化检索。
        # Precompute sparse matrices for vectorized retrieval if needed
        if self.config.use_vectorized_retrieval:
            logger.info("Precomputing sparse adjacency matrices for vectorized retrieval...")
            self._precompute_sparse_matrices()  #构建两个稀疏矩阵： (Entity-to-Sentence)、 (Sentence-to-Entity)
            e2s_shape = self.entity_to_sentence_sparse.shape
            s2e_shape = self.sentence_to_entity_sparse.shape
            e2s_nnz = self.entity_to_sentence_sparse._nnz()
            s2e_nnz = self.sentence_to_entity_sparse._nnz()
            logger.info(f"Matrices built: Entity-Sentence {e2s_shape}, Sentence-Entity {s2e_shape}")
            # 稀疏度百分比（非零元素比例）、非零元素数量
            logger.info(f"E2S Sparsity: {(1 - e2s_nnz / (e2s_shape[0] * e2s_shape[1])) * 100:.2f}% (nnz={e2s_nnz})")
            logger.info(f"S2E Sparsity: {(1 - s2e_nnz / (s2e_shape[0] * s2e_shape[1])) * 100:.2f}% (nnz={s2e_nnz})")
            logger.info(f"Device: {self.device}")

        retrieval_results = []
        for question_info in tqdm(questions, desc="Retrieving"):
            question = question_info["question"] #"When did Lothair Ii's mother die?
            question_embedding = self.config.embedding_model.encode(question,normalize_embeddings=True,show_progress_bar=False,batch_size=self.config.batch_size)
            seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores = self.get_seed_entities(question)
            if len(seed_entities) != 0:
                sorted_passage_hash_ids,sorted_passage_scores = self.graph_search_with_seed_entities(question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
                final_passage_hash_ids = sorted_passage_hash_ids[:self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[:self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.hash_id_to_text[passage_hash_id] for passage_hash_id in final_passage_hash_ids]
            else:
                # 当问题中没有命名实体时，使用BM25进行检索，即接使用问题和passage的向量相似度进行检索
                sorted_passage_indices,sorted_passage_scores = self.dense_passage_retrieval(question_embedding)
                final_passage_indices = sorted_passage_indices[:self.config.retrieval_top_k]
                final_passage_scores = sorted_passage_scores[:self.config.retrieval_top_k]
                final_passages = [self.passage_embedding_store.texts[idx] for idx in final_passage_indices]
            
            ###修改3.1 组装结构化、多模态的召回结果
            final_passages_structured = []
            for passage_hash_id in final_passage_hash_ids:
                # 获取原始文本 (包含前缀 idx:)
                raw_text_content = self.passage_embedding_store.hash_id_to_text[passage_hash_id]
                
                # 尝试去掉你在 index 里加的 "idx:" 前缀，让最后给大模型的文本更干净
                clean_text = raw_text_content.split(":", 1)[1] if ":" in raw_text_content[:10] else raw_text_content
                
                # 获取你之前存好的元数据
                meta = self.passage_metadata.get(passage_hash_id, {})
                
                final_passages_structured.append({
                    "hash_id": passage_hash_id,
                    "type": meta.get("type", "text"),
                    "caption": meta.get("caption", ""),
                    "modal_path": meta.get("modal_path", None),
                    "text": clean_text
                })
            ###3.1 结束
            
            result = {
                "question": question,
                # "sorted_passage": final_passages,
                "sorted_passage": final_passages_structured,
                "sorted_passage_scores": final_passage_scores,
                "gold_answer": question_info["answer"] #
            }
            retrieval_results.append(result)
        return retrieval_results
    
    def _precompute_sparse_matrices(self):
        """
        Precompute and cache sparse adjacency matrices for efficient vectorized retrieval using PyTorch.
        This is called once at the beginning of retrieve() to avoid rebuilding matrices per query.
        遍历每个实体及其关联的句子
        将实体哈希ID转换为索引
        将句子哈希ID转换为索引
        记录非零元素的位置 [实体索引, 句子索引]
        值设为 1.0（表示存在连接）
        """
        num_entities = len(self.entity_hash_ids)
        num_sentences = len(self.sentence_hash_ids)
        
        # Build entity-to-sentence matrix (Mention matrix) using COO format
        entity_to_sentence_indices = []
        entity_to_sentence_values = []
        
        for entity_hash_id, sentence_hash_ids in self.entity_hash_id_to_sentence_hash_ids.items():
            entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
            for sentence_hash_id in sentence_hash_ids:
                sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
                entity_to_sentence_indices.append([entity_idx, sentence_idx])
                entity_to_sentence_values.append(1.0)
        
        # Build sentence-to-entity matrix
        sentence_to_entity_indices = []
        sentence_to_entity_values = []
        
        for sentence_hash_id, entity_hash_ids in self.sentence_hash_id_to_entity_hash_ids.items():
            sentence_idx = self.sentence_embedding_store.hash_id_to_idx[sentence_hash_id]
            for entity_hash_id in entity_hash_ids:
                entity_idx = self.entity_embedding_store.hash_id_to_idx[entity_hash_id]
                sentence_to_entity_indices.append([sentence_idx, entity_idx])
                sentence_to_entity_values.append(1.0)
        # 转换为稀疏张量
        """
            假设：shape = (3, 6)  # 3个实体 × 6个句子
            entity_to_sentence_indices = [[0, 0], [0, 2], [1, 1], [2, 0], [2, 1], [2, 2]]
            entity_to_sentence_values = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            通过torch.tensor().t() 转化为以下稀疏张量，
            1. e2s_indices = torch.tensor([
                    [0, 0, 1, 1, 2, 2],  # 行索引（实体索引）
                    [0, 1, 2, 3, 4, 5]   # 列索引（句子索引）
                ], dtype=torch.long)
            2. values: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]   # 非零值
            3. shape: (3, 6)                            # 矩阵维度
        """
        # Convert to PyTorch sparse tensors (COO format, then convert to CSR for efficiency)
        if len(entity_to_sentence_indices) > 0:
            e2s_indices = torch.tensor(entity_to_sentence_indices, dtype=torch.long).t()
            e2s_values = torch.tensor(entity_to_sentence_values, dtype=torch.float32)
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                e2s_indices, e2s_values, (num_entities, num_sentences), device=self.device
            ).coalesce()
        else:
            self.entity_to_sentence_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.float32),
                (num_entities, num_sentences), device=self.device
            )
        
        if len(sentence_to_entity_indices) > 0:
            s2e_indices = torch.tensor(sentence_to_entity_indices, dtype=torch.long).t()
            s2e_values = torch.tensor(sentence_to_entity_values, dtype=torch.float32)
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                s2e_indices, s2e_values, (num_sentences, num_entities), device=self.device
            ).coalesce()
        else:
            self.sentence_to_entity_sparse = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.float32),
                (num_sentences, num_entities), device=self.device
            )
    # 传入的是问题向量、问题中实体的索引、文本、hashid和最高的得分
    def graph_search_with_seed_entities(self, question_embedding, seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores):
        if self.config.use_vectorized_retrieval:  # 如果使用向量化检索 entity_to_sentence_sparse
            entity_weights, actived_entities = self.calculate_entity_scores_vectorized(question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
        else:
            entity_weights, actived_entities = self.calculate_entity_scores(question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores)
        # Step 2: 阶段二初始化，计算段落初始分数 
        passage_weights = self.calculate_passage_scores(question_embedding,actived_entities)
        node_weights = entity_weights + passage_weights
        ppr_sorted_passage_indices,ppr_sorted_passage_scores = self.run_ppr(node_weights)
        return ppr_sorted_passage_indices,ppr_sorted_passage_scores
    #利用PPR算法对初始化后的图节点进行
    def run_ppr(self, node_weights):        
        # 处理节点权重，将无效值（NaN或负数）设为0 
        reset_prob = np.where(np.isnan(node_weights) | (node_weights < 0), 0, node_weights)
        # 利用pagerank算法计算节点的PageRank分数
        pagerank_scores = self.graph.personalized_pagerank(
            vertices=range(len(self.node_name_to_vertex_idx)),
            damping=self.config.damping,  # 阻尼系数
            directed=False,  # 是否是有向图
            weights='weight',  # 权重
            reset=reset_prob,  #个性化重置概率向量
            implementation='prpack'  #使用PRPACK算法实现
        )
        # 获取文档的PageRank分数，然后降序排序，获取降序后的passage索引、分数、hash_id
        doc_scores = np.array([pagerank_scores[idx] for idx in self.passage_node_indices])
        sorted_indices_in_doc_scores = np.argsort(doc_scores)[::-1]
        sorted_passage_scores = doc_scores[sorted_indices_in_doc_scores]
        
        sorted_passage_hash_ids = [
            self.vertex_idx_to_node_name[self.passage_node_indices[i]] 
            for i in sorted_indices_in_doc_scores
        ]
        
        return sorted_passage_hash_ids, sorted_passage_scores.tolist()

    def calculate_entity_scores(self,question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
        actived_entities = {}  #(entity_hash_id,entity_score,迭代轮数)
        # 初始化所有节点（实体、段落）的权重
        entity_weights = np.zeros(len(self.graph.vs["name"]))
        # 遍历问题中激活的实体（索引、实体、hash_id、分数），并更新实体权重
        for seed_entity_idx,seed_entity,seed_entity_hash_id,seed_entity_score in zip(seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 1)
            seed_entity_node_idx = self.node_name_to_vertex_idx[seed_entity_hash_id]
            entity_weights[seed_entity_node_idx] = seed_entity_score    
        used_sentence_hash_ids = set()  #用来存储已经使用的句子
        # 每一轮需要遍历的实体
        current_entities = actived_entities.copy()
        iteration = 1  # 迭代次数
        while len(current_entities) > 0 and iteration < self.config.max_iterations:
            new_entities = {}  # 本轮新增的实体
            for entity_hash_id, (entity_id, entity_score, tier) in current_entities.items():
                if entity_score < self.config.iteration_threshold:
                    continue
                # 获取该实体对应的所有句子哈希ID（该句子之前未使用过）
                sentence_hash_ids = [sid for sid in list(self.entity_hash_id_to_sentence_hash_ids[entity_hash_id]) if sid not in used_sentence_hash_ids]
                if not sentence_hash_ids:
                    continue
                # 获取所有句子的索引、嵌入向量
                sentence_indices = [self.sentence_embedding_store.hash_id_to_idx[sid] for sid in sentence_hash_ids]
                sentence_embeddings = self.sentence_embeddings[sentence_indices]
                question_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
                sentence_similarities = np.dot(sentence_embeddings, question_emb).flatten()
                # 降序排序通过entity_hash_id激活的所有句子与问题的相似度，取前topk（默认是1）个句子索引
                top_sentence_indices = np.argsort(sentence_similarities)[::-1][:self.config.top_k_sentence] 
                for top_sentence_index in top_sentence_indices:
                    # 获取句子的hash_id、分数，并将其添加到使用过的句子列表中
                    top_sentence_hash_id = sentence_hash_ids[top_sentence_index]
                    top_sentence_score = sentence_similarities[top_sentence_index]
                    used_sentence_hash_ids.add(top_sentence_hash_id)
                    # 获取该句子中的所有实体hash_id
                    entity_hash_ids_in_sentence = self.sentence_hash_id_to_entity_hash_ids[top_sentence_hash_id]
                    for next_entity_hash_id in entity_hash_ids_in_sentence:
                        # 将利用句子激活的实体中不够分数的实体跳过。 句子中新激活的实体分数 = 激活该句子所使用的实体分数*句子分数
                        next_entity_score = entity_score * top_sentence_score
                        if next_entity_score < self.config.iteration_threshold:
                            continue
                        # 获取实体的节点索引
                        next_enitity_node_idx = self.node_name_to_vertex_idx[next_entity_hash_id]
                        entity_weights[next_enitity_node_idx] += next_entity_score
                        new_entities[next_entity_hash_id] = (next_enitity_node_idx, next_entity_score, iteration+1)
            # 更新激活的实体列表
            actived_entities.update(new_entities)
            current_entities = new_entities.copy()
            iteration += 1
        return entity_weights, actived_entities

    
    def calculate_entity_scores_vectorized(self,question_embedding,seed_entity_indices,seed_entities,seed_entity_hash_ids,seed_entity_scores):
        """
        GPU-accelerated vectorized version using PyTorch sparse tensors.
        Uses sparse representation for both matrices and entity score vectors for maximum efficiency.
        Now includes proper dynamic pruning to match BFS behavior:
        - Sentence deduplication (tracks used sentences)
        - Per-entity top-k sentence selection
        - Proper threshold-based pruning
        """
        # Initialize entity weights
        entity_weights = np.zeros(len(self.graph.vs["name"]))
        num_entities = len(self.entity_hash_ids)
        num_sentences = len(self.sentence_hash_ids)
        
        # Compute all sentence similarities with the question at once  计算所有句子和问题的相似度 n*768 x 768*1 = n*1（n个句子和问题之间的相似度得分）
        question_emb = question_embedding.reshape(-1, 1) if len(question_embedding.shape) == 1 else question_embedding
        sentence_similarities_np = np.dot(self.sentence_embeddings, question_emb).flatten()
        
        # Convert to torch tensors and move to device 
        sentence_similarities = torch.from_numpy(sentence_similarities_np).float().to(self.device)
        
        # Track used sentences for deduplication (like BFS version)
        used_sentence_mask = torch.zeros(num_sentences, dtype=torch.bool, device=self.device)
        
        # Initialize seed entity scores as sparse tensor
        seed_indices = torch.tensor([[idx] for idx in seed_entity_indices], dtype=torch.long).t()
        seed_values = torch.tensor(seed_entity_scores, dtype=torch.float32)
        entity_scores_sparse = torch.sparse_coo_tensor(
            seed_indices, seed_values, (num_entities,), device=self.device
        ).coalesce()
        
        # Also maintain a dense accumulator for total scores
        entity_scores_dense = torch.zeros(num_entities, dtype=torch.float32, device=self.device)
        entity_scores_dense.scatter_(0, torch.tensor(seed_entity_indices, device=self.device), 
                                     torch.tensor(seed_entity_scores, dtype=torch.float32, device=self.device))
        
        # Initialize actived_entities
        actived_entities = {}
        for seed_entity_idx, seed_entity, seed_entity_hash_id, seed_entity_score in zip(
            seed_entity_indices, seed_entities, seed_entity_hash_ids, seed_entity_scores
        ):
            actived_entities[seed_entity_hash_id] = (seed_entity_idx, seed_entity_score, 0)
            seed_entity_node_idx = self.node_name_to_vertex_idx[seed_entity_hash_id]
            entity_weights[seed_entity_node_idx] = seed_entity_score
        
        current_entity_scores_sparse = entity_scores_sparse
        
        # Iterative matrix-based propagation using sparse matrices on GPU
        for iteration in range(1, self.config.max_iterations):
            # Convert sparse tensor to dense for threshold operation
            current_entity_scores_dense = current_entity_scores_sparse.to_dense()
            
            # Apply threshold to current scores
            current_entity_scores_dense = torch.where(
                current_entity_scores_dense >= self.config.iteration_threshold, 
                current_entity_scores_dense, 
                torch.zeros_like(current_entity_scores_dense)
            )
            
            # Get non-zero indices for sparse representation
            nonzero_mask = current_entity_scores_dense > 0
            nonzero_indices = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1)
            
            if len(nonzero_indices) == 0:
                break
            
            # Extract non-zero values and create sparse tensor
            nonzero_values = current_entity_scores_dense[nonzero_indices]
            current_entity_scores_sparse = torch.sparse_coo_tensor(
                nonzero_indices.unsqueeze(0), nonzero_values, (num_entities,), device=self.device
            ).coalesce()
            
            # Step 1: Sparse entity scores @ Sparse E2S matrix
            # Convert sparse vector to 2D for matrix multiplication
            current_scores_2d = torch.sparse_coo_tensor(
                torch.stack([nonzero_indices, torch.zeros_like(nonzero_indices)]),
                nonzero_values,
                (num_entities, 1),
                device=self.device
            ).coalesce()
            
            # E @ E2S -> sentence activation scores (sparse @ sparse = dense)
            sentence_activation = torch.sparse.mm(
                self.entity_to_sentence_sparse.t(),
                current_scores_2d
            )
            # Convert to dense before squeeze to avoid CUDA sparse tensor issues
            if sentence_activation.is_sparse:
                sentence_activation = sentence_activation.to_dense()
            sentence_activation = sentence_activation.squeeze()
            
            # Apply sentence deduplication: mask out used sentences
            sentence_activation = torch.where(
                used_sentence_mask,
                torch.zeros_like(sentence_activation),
                sentence_activation
            )
            
            # Step 2: Per-entity top-k sentence selection
            # This matches BFS behavior: each entity independently selects its top-k sentences
            selected_sentence_indices_list = []
            
            if len(nonzero_indices) > 0 and self.config.top_k_sentence > 0:
                # Iterate through each active entity
                for i, entity_idx in enumerate(nonzero_indices):
                    entity_score = nonzero_values[i]
                    
                    # Get sentences connected to this entity from the sparse matrix
                    # entity_to_sentence_sparse shape: (num_entities, num_sentences)
                    entity_row = self.entity_to_sentence_sparse[entity_idx].coalesce()
                    entity_sentence_indices = entity_row.indices()[0]  # Get column indices
                    
                    if len(entity_sentence_indices) == 0:
                        continue
                    
                    # Filter out already used sentences
                    sentence_mask = ~used_sentence_mask[entity_sentence_indices]
                    available_sentence_indices = entity_sentence_indices[sentence_mask]
                    
                    if len(available_sentence_indices) == 0:
                        continue
                    
                    # Get sentence similarities (for ranking)
                    sentence_sims = sentence_similarities[available_sentence_indices]
                    
                    # Select top-k sentences based ONLY on sentence similarity (matches BFS line 240)
                    # NOT weighted by entity_score at selection time
                    k = min(self.config.top_k_sentence, len(sentence_sims))
                    if k > 0:
                        top_k_values, top_k_local_indices = torch.topk(sentence_sims, k)
                        top_k_sentence_indices = available_sentence_indices[top_k_local_indices]
                        selected_sentence_indices_list.append(top_k_sentence_indices)
                
                # Merge all selected sentences (with deduplication via unique)
                if len(selected_sentence_indices_list) > 0:
                    all_selected_sentences = torch.cat(selected_sentence_indices_list)
                    unique_selected_sentences = torch.unique(all_selected_sentences)
                    
                    # Mark selected sentences as used
                    used_sentence_mask[unique_selected_sentences] = True
                    
                    # Compute weighted sentence scores for propagation
                    # weighted_score = sentence_activation * sentence_similarity
                    weighted_sentence_scores = sentence_activation * sentence_similarities
                    
                    # Zero out non-selected sentences
                    mask = torch.zeros(num_sentences, dtype=torch.bool, device=self.device)
                    mask[unique_selected_sentences] = True
                    weighted_sentence_scores = torch.where(
                        mask,
                        weighted_sentence_scores,
                        torch.zeros_like(weighted_sentence_scores)
                    )
                else:
                    # No sentences selected, create zero vector
                    weighted_sentence_scores = torch.zeros(num_sentences, dtype=torch.float32, device=self.device)
            else:
                # No active entities or top_k_sentence is 0
                weighted_sentence_scores = torch.zeros(num_sentences, dtype=torch.float32, device=self.device)
            
            # Step 3: Weighted sentences @ S2E -> propagate to next entities
            # Convert to sparse for more efficient computation
            weighted_nonzero_mask = weighted_sentence_scores > 0
            weighted_nonzero_indices = torch.nonzero(weighted_nonzero_mask, as_tuple=False).squeeze(-1)
            
            if len(weighted_nonzero_indices) > 0:
                weighted_nonzero_values = weighted_sentence_scores[weighted_nonzero_indices]
                weighted_scores_2d = torch.sparse_coo_tensor(
                    torch.stack([weighted_nonzero_indices, torch.zeros_like(weighted_nonzero_indices)]),
                    weighted_nonzero_values,
                    (num_sentences, 1),
                    device=self.device
                ).coalesce()
                
                next_entity_scores_result = torch.sparse.mm(
                    self.sentence_to_entity_sparse.t(),
                    weighted_scores_2d
                )
                # Convert to dense before squeeze to avoid CUDA sparse tensor issues
                if next_entity_scores_result.is_sparse:
                    next_entity_scores_result = next_entity_scores_result.to_dense()
                next_entity_scores_dense = next_entity_scores_result.squeeze()
            else:
                next_entity_scores_dense = torch.zeros(num_entities, dtype=torch.float32, device=self.device)
            
            # Update entity scores (accumulate in dense format)
            entity_scores_dense += next_entity_scores_dense
            
            # Update actived_entities dictionary (record last trigger like BFS)
            # This matches BFS behavior: unconditionally update for entities above threshold
            next_entity_scores_np = next_entity_scores_dense.cpu().numpy()
            active_indices = np.where(next_entity_scores_np >= self.config.iteration_threshold)[0]
            for entity_idx in active_indices:
                score = next_entity_scores_np[entity_idx]
                entity_hash_id = self.entity_hash_ids[entity_idx]
                # Unconditionally update to record the last trigger (matches BFS line 252)
                actived_entities[entity_hash_id] = (entity_idx, float(score), iteration)
            
            # Prepare sparse tensor for next iteration
            next_nonzero_mask = next_entity_scores_dense > 0
            next_nonzero_indices = torch.nonzero(next_nonzero_mask, as_tuple=False).squeeze(-1)
            if len(next_nonzero_indices) > 0:
                next_nonzero_values = next_entity_scores_dense[next_nonzero_indices]
                current_entity_scores_sparse = torch.sparse_coo_tensor(
                    next_nonzero_indices.unsqueeze(0), next_nonzero_values, 
                    (num_entities,), device=self.device
                ).coalesce()
            else:
                break
        
        # Convert back to numpy for final processing
        entity_scores_final = entity_scores_dense.cpu().numpy()
        
        # Map entity scores to graph node weights (only for non-zero scores)
        nonzero_indices = np.where(entity_scores_final > 0)[0]
        for entity_idx in nonzero_indices:
            score = entity_scores_final[entity_idx]
            entity_hash_id = self.entity_hash_ids[entity_idx]
            entity_node_idx = self.node_name_to_vertex_idx[entity_hash_id]
            entity_weights[entity_node_idx] = float(score)
        
        return entity_weights, actived_entities

    def calculate_passage_scores(self, question_embedding, actived_entities):
        passage_weights = np.zeros(len(self.graph.vs["name"]))
        #DPR相似度计算：计算所有的passage与question的相似度，并且降序排序，返回passage的索引和相似度
        dpr_passage_indices, dpr_passage_scores = self.dense_passage_retrieval(question_embedding)
        # 对passage的相似度进行归一化
        dpr_passage_scores = min_max_normalize(dpr_passage_scores)
        # 遍历所有的passage
        for i, dpr_passage_index in enumerate(dpr_passage_indices):
            total_entity_bonus = 0  # 当前passage中包含的激活实体得分奖励
            passage_hash_id = self.passage_embedding_store.hash_ids[dpr_passage_index]
            dpr_passage_score = dpr_passage_scores[i]
            passage_text_lower = self.passage_embedding_store.hash_id_to_text[passage_hash_id].lower()
            # 获取当前passage中包含的激活实体
            for entity_hash_id, (entity_id, entity_score, tier) in actived_entities.items():
                entity_lower = self.entity_embedding_store.hash_id_to_text[entity_hash_id].lower()
                entity_occurrences = passage_text_lower.count(entity_lower)  #计算实体在passage中的出现的次数
                if entity_occurrences > 0:
                    denom = tier if tier >= 1 else 1  #迭代层数，越小越重要
                    entity_bonus = entity_score * math.log(1 + entity_occurrences) / denom
                    total_entity_bonus += entity_bonus
            # 计算该passage的分数
            passage_score = self.config.passage_ratio * dpr_passage_score + math.log(1 + total_entity_bonus)
            #在图中找到对应的passage节点索引
            passage_node_idx = self.node_name_to_vertex_idx[passage_hash_id]  
            # 更新该passage在图中的权重
            passage_weights[passage_node_idx] = passage_score * self.config.passage_node_weight
        return passage_weights

    #计算问题和段落的相似度
    def dense_passage_retrieval(self, question_embedding):
        question_emb = question_embedding.reshape(1, -1)
        question_passage_similarities = np.dot(self.passage_embeddings, question_emb.T).flatten()
        sorted_passage_indices = np.argsort(question_passage_similarities)[::-1]
        sorted_passage_scores = question_passage_similarities[sorted_passage_indices].tolist()
        return sorted_passage_indices, sorted_passage_scores
    
    #
    def get_seed_entities(self, question):
        """
            # 假设知识库中有5个实体向量
            self.entity_embeddings = np.array([
                [0.8, 0.1, 0.2, ...],  # Apple公司向量
                [0.3, 0.9, 0.1, ...],  # Microsoft公司向量
                [0.2, 0.1, 0.8, ...],  # Google公司向量
                [0.7, 0.2, 0.3, ...],  # Steve Jobs人名向量
                [0.1, 0.8, 0.2, ...],  # Bill Gates人名向量
            ])
            # shape = (5, 768)

            # 关键计算：矩阵乘法
            similarities = np.dot(self.entity_embeddings, question_entity_embeddings.T)
            # 计算过程：
            # (5×768) @ (768×2) = (5×2) 相似度矩阵
                           查询实体1  查询实体2
                            (Apple)    (Microsoft)
                实体0(Apple)    0.85       0.25
                实体1(Microsoft) 0.30       0.92
                实体2(Google)    0.18       0.20
                实体3(Steve Jobs) 0.45       0.15
                实体4(Bill Gates) 0.12       0.78
        """
        # 从用户的问题中提取出关键实体
        question_entities = list(self.spacy_ner.question_ner(question))
        if len(question_entities) == 0:
            return [],[],[],[]
        #将提取出的实体通过all-mpnet-base-v2模型转化为向量，并开启归一化
        question_entity_embeddings = self.config.embedding_model.encode(question_entities,normalize_embeddings=True,show_progress_bar=False,batch_size=self.config.batch_size)
        ## self.entity_embeddings 是形状为 (N, D) 的矩阵，包含知识库中所有 n 个实体的向量 (1000, 768) (768, m)
        # question_entity_embeddings.T 是形状为 (D, M) 的矩阵，包含 M 个查询实体的向量
        similarities = np.dot(self.entity_embeddings, question_entity_embeddings.T)
        seed_entity_indices = []
        seed_entity_texts = []
        seed_entity_hash_ids = []
        seed_entity_scores = []  
        #计算出相似度矩阵后，系统遍历每个查询实体，找出得分最高的那个知识库实体。     
        for query_entity_idx in range(len(question_entities)):
            entity_scores = similarities[:, query_entity_idx]  # 取第query_entity_idx列
            # 找到相似度最高的索引
            best_entity_idx = np.argmax(entity_scores)
            best_entity_score = entity_scores[best_entity_idx]
            # 获取该索引对应的知识库实体的hash_id
            best_entity_hash_id = self.entity_hash_ids[best_entity_idx]
            # 获取该实体的文本
            best_entity_text = self.entity_embedding_store.hash_id_to_text[best_entity_hash_id]
            # 添加索引、文本、分数、hash_id
            seed_entity_indices.append(best_entity_idx)
            seed_entity_texts.append(best_entity_text)
            seed_entity_hash_ids.append(best_entity_hash_id)
            seed_entity_scores.append(best_entity_score)
        return seed_entity_indices, seed_entity_texts, seed_entity_hash_ids, seed_entity_scores
    #修改2：传入的不在是一个单纯的passage，而是一个包含passage的一个多模态块
    def index(self, multimodal_chunks):
        # 初始化两个统计字典，分别存储节点间关系和实体到句子的关系统计
        self.node_to_node_stats = defaultdict(dict)
        self.entity_to_sentence_stats = defaultdict(dict)
        
        ##修改2.1
        passages_text = []    
        from src.utils import compute_mdhash_id
        # 2. 【新增】解析多模态输入，提取文本并构建元数据映射
        for idx, chunk in enumerate(multimodal_chunks):
            # 兼容你的第一阶段 JSON 字典格式输入
            if isinstance(chunk, dict):
                # 【核心关键】：必须拼接 f"{idx}:"，因为原代码的 add_adjacent_passage_edges() 
                # 严重依赖正则表达式 r'^(\d+):' 来构建相邻段落的顺序边！
                text_content = f"{idx}:{chunk['content']}"
                passages_text.append(text_content)
                
                # 计算与 EmbeddingStore 内部存储逻辑完全一致的 hash_id
                hash_id = compute_mdhash_id(text_content, prefix="passage-")
                
                # 将多模态元数据绑定到 hash_id 上
                self.passage_metadata[hash_id] = {
                    "id": chunk.get("id", f"chunk_{idx}"),
                    "type": chunk.get("type", "text"),
                    "caption": chunk.get("caption", ""),
                    # 这里的路径是images/406xxxxxx 后面可能有影响
                    "modal_path": chunk.get("modal_path", None)
                }
            else:
                # 兼容旧版本的纯文本字符串输入

                text_content = f"{idx}:{chunk['content']}"
                passages_text.append(text_content)
        ##修改2.2
        # 3. 【新增】将元数据持久化到本地，这样以后直接启动 QA 时也能读取到图片路径
        import os, json
        metadata_path = os.path.join(self.config.working_dir, self.dataset_name, "passage_metadata.json")
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.passage_metadata, f, ensure_ascii=False, indent=4)

        
        # 对文本块生成hash_id和嵌入向量，然后存储到内存中，并且得到对应的映射关系
        # self.passage_embedding_store.insert_text(passages)
        ##修改2.3   
        self.passage_embedding_store.insert_text(passages_text)

        # 获取从哈希ID到文本内容的映射关系
        hash_id_to_passage = self.passage_embedding_store.get_hash_id_to_text()
        # 加载已有的NER（命名实体识别）结果，区分已处理和新添加的文本块
        existing_passage_hash_id_to_entities,existing_sentence_to_entities, new_passage_hash_ids = self.load_existing_data(hash_id_to_passage.keys())
        if len(new_passage_hash_ids) > 0:
            # 获取需要进行实体识别的新添加文本块
            new_hash_id_to_passage = {k : hash_id_to_passage[k] for k in new_passage_hash_ids}
            # 命名实体识别
            new_passage_hash_id_to_entities,new_sentence_to_entities = self.spacy_ner.batch_ner(new_hash_id_to_passage, self.config.max_workers)
            # 将新的和旧的合并命名实体
            self.merge_ner_results(existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_id_to_entities, new_sentence_to_entities)
        self.save_ner_results(existing_passage_hash_id_to_entities, existing_sentence_to_entities)
        # 提取图节点和边
        entity_nodes, sentence_nodes,passage_hash_id_to_entities,self.entity_to_sentence,self.sentence_to_entity = self.extract_nodes_and_edges(existing_passage_hash_id_to_entities, existing_sentence_to_entities)
        self.sentence_embedding_store.insert_text(list(sentence_nodes))
        self.entity_embedding_store.insert_text(list(entity_nodes))
        # 构建实体-句子和句子-实体映射
        self.entity_hash_id_to_sentence_hash_ids = {}
        for entity, sentence in self.entity_to_sentence.items():
            entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
            self.entity_hash_id_to_sentence_hash_ids[entity_hash_id] = [self.sentence_embedding_store.text_to_hash_id[s] for s in sentence]

        self.sentence_hash_id_to_entity_hash_ids = {}
        for sentence, entities in self.sentence_to_entity.items():
            sentence_hash_id = self.sentence_embedding_store.text_to_hash_id[sentence]
            self.sentence_hash_id_to_entity_hash_ids[sentence_hash_id] = [self.entity_embedding_store.text_to_hash_id[e] for e in entities]
        # 9. 添加图连接
        # 连接实体和passage之间的边
        self.add_entity_to_passage_edges(passage_hash_id_to_entities)
        # 相邻passage之间进行连接
        self.add_adjacent_passage_edges()
        # 添加到图中
        self.augment_graph()
        output_graphml_path = os.path.join(self.config.working_dir,self.dataset_name, "LinearRAG.graphml")
        os.makedirs(os.path.dirname(output_graphml_path), exist_ok=True)   
        self.graph.write_graphml(output_graphml_path)

    def add_adjacent_passage_edges(self):
        passage_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        # 匹配以数字加冒号开头的字符串
        index_pattern = re.compile(r'^(\d+):')
        indexed_items = [
            (int(match.group(1)), node_key)  # 将匹配到的数字转换为整数
            # 匹配以数字加冒号开头的字符串 列表的内容：(数字, node_key)
            for node_key, text in passage_id_to_text.items()
            if (match := index_pattern.match(text.strip()))
        ]
        # 按数字索引排序
        indexed_items.sort(key=lambda x: x[0])
        for i in range(len(indexed_items) - 1):
            # 获取数字索引对应的节点（passage_id）
            current_node = indexed_items[i][1]
            # 获取下一个数字索引对应的节点（passage_id）
            next_node = indexed_items[i + 1][1]
            # 对两个相邻的passage的边进行连接
            self.node_to_node_stats[current_node][next_node] = 1.0

    def augment_graph(self):
        # 实体和段落节点添加到图中，并建立节点索引映射。
        self.add_nodes()
        # 
        self.add_edges()

    def add_nodes(self):
        # 找到图中已经存在的节点字典： 节点名称 -> 节点对象   并且判断该节点是否已经存在
        existing_nodes = {v["name"]: v for v in self.graph.vs if "name" in v.attributes()} 
        entity_hash_id_to_text = self.entity_embedding_store.get_hash_id_to_text()
        passage_hash_id_to_text = self.passage_embedding_store.get_hash_id_to_text()
        # 合并两个映射，形成所有待添加节点的总映射
        all_hash_id_to_text = {**entity_hash_id_to_text, **passage_hash_id_to_text}

        passage_hash_ids = set(passage_hash_id_to_text.keys())
        
        for hash_id, text in all_hash_id_to_text.items():
            if hash_id not in existing_nodes:
                self.graph.add_vertex(name=hash_id, content=text)
        # 创建段落和实体在图中的索引字典：{节点名称 -> 节点索引} {"entity_001": 0, "passage_001": 1}
        self.node_name_to_vertex_idx = {v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()}   
        # 创建字典：找到段落的在图中节点的索引 {000 =41732,001 =41537...}
        self.passage_node_indices = [
            self.node_name_to_vertex_idx[passage_id] 
            for passage_id in passage_hash_ids 
            if passage_id in self.node_name_to_vertex_idx
        ]

    def add_edges(self):
        # 添加边 [(node_hash_id,neighbor_hash_id),(node_hash_id,neighbor_hash_id)]
        edges = []
        # 给对应的边赋权重 [weight1,weight2,...]
        weights = []
        for node_hash_id, node_to_node_stats in self.node_to_node_stats.items():
            for neighbor_hash_id, weight in node_to_node_stats.items():
                if node_hash_id == neighbor_hash_id:
                    continue
                edges.append((node_hash_id, neighbor_hash_id))
                weights.append(weight)
        # 添加边和权重
        self.graph.add_edges(edges)
        self.graph.es['weight'] = weights

    def add_entity_to_passage_edges(self, passage_hash_id_to_entities):
        passage_to_entity_count ={} 
        passage_to_all_score = defaultdict(int)
        for passage_hash_id, entities in passage_hash_id_to_entities.items():
            passage = self.passage_embedding_store.hash_id_to_text[passage_hash_id]
            for entity in entities:
                entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
                # 计算entity出现的次数
                count = passage.count(entity)
                # 将entity出现的次数加入到passage_to_entity_count中
                passage_to_entity_count[(passage_hash_id, entity_hash_id)] = count
                # 将entity出现的次数加入到passage_to_all_score中
                passage_to_all_score[passage_hash_id] += count
        for (passage_hash_id, entity_hash_id), count in passage_to_entity_count.items():
            score = count / passage_to_all_score[passage_hash_id]
            # 实体和passage的分数（边的连接）
            self.node_to_node_stats[passage_hash_id][entity_hash_id] = score

    def extract_nodes_and_edges(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities):
        # 获取所有的实体节点
        entity_nodes = set()
        # 获取所有的句子节点
        sentence_nodes = set()
        # 
        passage_hash_id_to_entities = defaultdict(set)
        entity_to_sentence= defaultdict(set)
        sentence_to_entity = defaultdict(set)
        for passage_hash_id, entities in existing_passage_hash_id_to_entities.items():
            for entity in entities:
                entity_nodes.add(entity)
                # 
                passage_hash_id_to_entities[passage_hash_id].add(entity)
        for sentence,entities in existing_sentence_to_entities.items():
            # 添加句子节点
            sentence_nodes.add(sentence)
            for entity in entities:
                # 实体到句子 实体：句子
                entity_to_sentence[entity].add(sentence)
                # 句子到实体 句子：实体
                sentence_to_entity[sentence].add(entity)
        return entity_nodes, sentence_nodes, passage_hash_id_to_entities, entity_to_sentence, sentence_to_entity

    def merge_ner_results(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities, new_passage_hash_id_to_entities, new_sentence_to_entities):
        existing_passage_hash_id_to_entities.update(new_passage_hash_id_to_entities)
        existing_sentence_to_entities.update(new_sentence_to_entities)
        return existing_passage_hash_id_to_entities, existing_sentence_to_entities

    def save_ner_results(self, existing_passage_hash_id_to_entities, existing_sentence_to_entities):
        with open(self.ner_results_path, "w") as f:
            json.dump({"passage_hash_id_to_entities": existing_passage_hash_id_to_entities, "sentence_to_entities": existing_sentence_to_entities}, f)
