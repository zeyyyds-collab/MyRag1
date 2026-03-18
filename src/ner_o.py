# import spacy
# from collections import defaultdict
# import pdb


# class SpacyNER:
#     def __init__(self,spacy_model):
#         self.spacy_model = spacy.load(spacy_model)

#     def batch_ner(self, hash_id_to_passage, max_workers):
#         # 
#         passage_list = list(hash_id_to_passage.values())  #000 ='0:0:teutberga ( died 11 ...
#         batch_size = len(passage_list) // max_workers
#         # 将批量数据传入spacy，进行
#         docs_list = self.spacy_model.pipe(passage_list,batch_size=batch_size)
#         passage_hash_id_to_entities = {}
#         sentence_to_entities = defaultdict(list)
#         for idx,doc in enumerate(docs_list):
#             # 获取当前文档的passage_hash_id
#             passage_hash_id = list(hash_id_to_passage.keys())[idx]
#             # 获取单个文档的实体和句子的实体
#             single_passage_hash_id_to_entities,single_sentence_to_entities = self.extract_entities_sentences(doc,passage_hash_id)
#             passage_hash_id_to_entities.update(single_passage_hash_id_to_entities)
#             # 获取单个文档的句子和实体的字典，将其存放到全局变量中
#             for sent, ents in single_sentence_to_entities.items():
#                 for e in ents:
#                     if e not in sentence_to_entities[sent]:
#                         sentence_to_entities[sent].append(e)
#         return passage_hash_id_to_entities,sentence_to_entities
            
#     def extract_entities_sentences(self, doc,passage_hash_id):
#         # SpaCy 模型会自动对输入的文档进行句子分割
#         # 创建一个空的字典，用于存储每个句子中的实体
#         sentence_to_entities = defaultdict(list)
#         unique_entities = set()
#         # 创建一个空字典，用于存储每个句子所包含的实体
#         passage_hash_id_to_entities = {}
#         # pdb.set_trace()  # 注释掉调试断点
#         # 获取该passage中的实体
#         for ent in doc.ents: 
#             # 
#             if ent.label_ == "ORDINAL" or ent.label_ == "CARDINAL":
#                 continue
#             # 这里获取实体所在句子的文本 ent.sent返回该实体所在句子对象，ent.sent.text返回句子对象的文本
#             sent_text = ent.sent.text
#             # 获取实体的文本 ent.text返回实体的文本
#             ent_text = ent.text
#             # 若是该实体在句子中未出现过，就将该实体加入该句子的实体列表中
#             if ent_text not in sentence_to_entities[sent_text]:
#                 sentence_to_entities[sent_text].append(ent_text)
#             # 所有实体的集合，句子之间的实体可能重复，这里是保存所有去重后的实体
#             unique_entities.add(ent_text)
#         passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
#         return passage_hash_id_to_entities,sentence_to_entities

#     def question_ner(self, question: str):
#         doc = self.spacy_model(question)
#         question_entities = set()
#         for ent in doc.ents:
#             if ent.label_ == "ORDINAL" or ent.label_ == "CARDINAL":
#                 continue
#             question_entities.add(ent.text.lower())
#         return question_entities



import spacy
from collections import defaultdict
import re

class SpacyNER:
    def __init__(self, spacy_model):
        self.spacy_model = spacy.load(spacy_model)
        # 1. 编译锚点正则表达式：匹配大小写不敏感的 Figure X, Fig. X, Table X, Tab. X
        self.anchor_pattern = re.compile(r'(?i)(?:figure|fig\.?|table|tab\.?)\s*\d+')

    def normalize_anchor(self, anchor_text):
            """将锚点统一归一化为 'Figure X' 或 'Table X' 格式，其他实体保留原样"""
            import re
            # 提取数字部分
            match = re.search(r'\d+', anchor_text)
            if not match:
                return anchor_text
            num = match.group()
            
            # 判断是图还是表，并拼接为标准格式
            lower_text = anchor_text.lower()
            if 'fig' in lower_text or 'figure' in lower_text:
                return f"Figure {num}"
            elif 'tab' in lower_text or 'table' in lower_text:
                return f"Table {num}"
                
            return anchor_text

    def clean_entity(self, text):
        """清洗实体，过滤掉引文乱码和标点伪影"""
        # text = text.strip().lower() # 统一小写，避免 Attention 和 attention 变成两个节点
        
        # 过滤过短的无意义实体
        if len(text) < 2:
            return None
        # 过滤包含年份引文乱码、网址或省略号的脏数据 (例如 "brockett.20o5", "abs/1804")
        if "..." in text or ".20" in text or ".19" in text or "http" in text or "arxiv" in text:
            return None
        # 过滤包含 LaTeX 常见特殊符号的乱码
        if any(c in text for c in ['$', '\\', '{', '}']):
            return None
            
        return text

    def batch_ner(self, hash_id_to_passage, max_workers):
        passage_list = list(hash_id_to_passage.values())
        batch_size = max(1, len(passage_list) // max_workers) # 防止 max_workers 过大导致 batch_size 为 0
        docs_list = self.spacy_model.pipe(passage_list, batch_size=batch_size)
        
        passage_hash_id_to_entities = {}
        sentence_to_entities = defaultdict(list)
        
        for idx, doc in enumerate(docs_list):
            passage_hash_id = list(hash_id_to_passage.keys())[idx]
            single_passage_hash_id_to_entities, single_sentence_to_entities = self.extract_entities_sentences(doc, passage_hash_id)
            passage_hash_id_to_entities.update(single_passage_hash_id_to_entities)
            
            for sent, ents in single_sentence_to_entities.items():
                for e in ents:
                    if e not in sentence_to_entities[sent]:
                        sentence_to_entities[sent].append(e)
                        
        return passage_hash_id_to_entities, sentence_to_entities
            
    def extract_entities_sentences(self, doc, passage_hash_id):
        sentence_to_entities = defaultdict(list)
        unique_entities = set()
        passage_hash_id_to_entities = {}

        # === 第一步：提取常规学术实体 ===
        for ent in doc.ents: 
            if ent.label_ in ["ORDINAL", "CARDINAL"]:
                continue
                
            # 使用清洗函数过滤乱码并转换为小写
            ent_text = self.clean_entity(ent.text)
            if not ent_text:
                continue

            sent_text = ent.sent.text
            if ent_text not in sentence_to_entities[sent_text]:
                sentence_to_entities[sent_text].append(ent_text)
            unique_entities.add(ent_text)

        # === 第二步：强制提取并归一化图表锚点 ===
        doc_text = doc.text
        anchors = self.anchor_pattern.findall(doc_text)
        
        for anchor in anchors:
            anchor_norm = self.normalize_anchor(anchor)
            # anchor_norm = anchor
            unique_entities.add(anchor_norm)
            
            # 将锚点绑定到它所在的句子
            for sent in doc.sents:
                if anchor in sent.text:
                    if anchor_norm not in sentence_to_entities[sent.text]:
                        sentence_to_entities[sent.text].append(anchor_norm)

        passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
        return passage_hash_id_to_entities, sentence_to_entities

    def question_ner(self, question: str):
        doc = self.spacy_model(question)
        question_entities = set()
        
        # 1. 提取提问中的常规实体
        for ent in doc.ents:
            if ent.label_ in ["ORDINAL", "CARDINAL"]:
                continue
            ent_text = self.clean_entity(ent.text)
            if ent_text:
                question_entities.add(ent_text)
                
        # 2. 提取提问中的锚点 (例如用户问 "What is shown in Fig 1?")
        anchors = self.anchor_pattern.findall(question)
        for anchor in anchors:
            anchor_norm = self.normalize_anchor(anchor)
            # anchor_norm = anchor
            question_entities.add(anchor_norm)
            
        return question_entities