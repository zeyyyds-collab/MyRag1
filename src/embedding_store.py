from copy import deepcopy
from src.utils import compute_mdhash_id
import numpy as np
import pandas as pd
import os

class EmbeddingStore:
    def __init__(self, embedding_model, db_filename, batch_size, namespace):
        self.embedding_model = embedding_model
        self.db_filename = db_filename
        self.batch_size = batch_size
        self.namespace = namespace
        
        self.hash_ids = []
        self.texts = []
        self.embeddings = []
        self.hash_id_to_text = {}
        self.hash_id_to_idx = {}
        self.text_to_hash_id = {}
        
        self._load_data()
    
    def _load_data(self):
        if os.path.exists(self.db_filename):
            # 从 Parquet 文件读取已保存的数据：id、test、向量
            df = pd.read_parquet(self.db_filename)
            self.hash_ids = df["hash_id"].values.tolist() # passage_hash_id、sentence_hash_id
            self.texts = df["text"].values.tolist()
            self.embeddings = df["embedding"].values.tolist()
            # 索引映射、内容映射、反向索引映射 
            # 哈希ID到列表索引的映射 {"passage-001": 0, "passage-002": 1, "passage-003": 2}
            self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
            # 创建哈希ID到文本内容的映射 {"passage-001": "This is a passage...", "passage-002": "Another passage..."}
            self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
            self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
            print(f"[{self.namespace}] Loaded {len(self.hash_ids)} records from {self.db_filename}")
        
    def insert_text(self, text_list):
        nodes_dict = {}
        # 为每个text生成mdhash， id: text这种形式，利用prefix和md5得到mdhash
        for text in text_list:
            nodes_dict[compute_mdhash_id(text, prefix=self.namespace + "-")] = {'content': text}
        # 获取所有的hash_id
        all_hash_ids = list(nodes_dict.keys())
        # 获取已经存在的hash_id，之前存储过
        existing = set(self.hash_ids)
        # 获取以前不存在的hash_id和文本text 的hash_id
        missing_ids = [h for h in all_hash_ids if h not in existing]      
        texts_to_encode = [nodes_dict[hash_id]["content"] for hash_id in missing_ids]
        # 给每一个文本（passage、sentence、entity）生成文本嵌入向量
        all_embeddings = self.embedding_model.encode(texts_to_encode,normalize_embeddings=True, show_progress_bar=False,batch_size=self.batch_size)
        # 更新存储，将缺失的嵌入向量写入数据库 (hash_id,text,embedding)
        self._upsert(missing_ids, texts_to_encode, all_embeddings)

    def _upsert(self, hash_ids, texts, embeddings):
        # 把新增的id写入到self.hash_ids中
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)
        self.embeddings.extend(embeddings)
        
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
        self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
        
        self._save_data()

    def _save_data(self):
        data_to_save = pd.DataFrame({
            "hash_id": self.hash_ids,
            "text": self.texts,
            "embedding": self.embeddings
        })
        os.makedirs(os.path.dirname(self.db_filename), exist_ok=True)
        data_to_save.to_parquet(self.db_filename, index=False)
      
    def get_hash_id_to_text(self):
        return deepcopy(self.hash_id_to_text)
    
    def encode_texts(self, texts):
        return self.embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=self.batch_size)
    
    def get_embeddings(self, hash_ids):
        if not hash_ids:
            return np.array([])
        indices = np.array([self.hash_id_to_idx[h] for h in hash_ids], dtype=np.intp)
        embeddings = np.array(self.embeddings)[indices]
        return embeddings