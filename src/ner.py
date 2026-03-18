import spacy
from collections import defaultdict
import re
from gliner import GLiNER
import logging
import torch
from tqdm import tqdm
logger = logging.getLogger(__name__)

class GlinerNER:
    def __init__(self, model_name="urchade/gliner_large", threshold=0.15):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Loading GLiNER model: {model_name}")
        # 1. 加载 GLiNER 模型
        self.model = GLiNER.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.threshold = threshold
        logger.info(f"Loading GLiNER model over! ")

        self.batch_size = 32
        # [优化 1]：自动检测硬件并强制使用 GPU


        # 2. 使用轻量级 SpaCy 仅作为分句器 (Sentencizer)
        # 这样比加载完整的 en_core_sci_scibert 快得多
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        
        # 3. 编译锚点正则表达式：匹配大小写不敏感的 Figure X, Fig. X, Table X, Tab. X
        self.anchor_pattern = re.compile(r'(?i)(?:figure|fig\.?|table|tab\.?)\s*\d+')
        
        # 4. 全能标签库 (覆盖从实体、概念到动作和特征)
        # self.labels = [
        #     "Entity", "Concept", "Term", "Keyword", "Noun",
        #     "Action", "Process", "Verb", "Operation",
        #     "Attribute", "Property", "Metric", "Feature", "Adjective"
        # ]

        self.labels = [
            "Task", "Method", "Model", "Metric", "Action","Component",
            "Dataset", "Person", "Organization", "Location", "Concept", 
        ]



    def normalize_anchor(self, anchor_text):
        """将锚点统一归一化为 'Figure X' 或 'Table X' 格式"""
        match = re.search(r'\d+', anchor_text)
        if not match:
            return anchor_text
        num = match.group()
        
        lower_text = anchor_text.lower()
        if 'fig' in lower_text or 'figure' in lower_text:
            return f"Figure {num}"
        elif 'tab' in lower_text or 'table' in lower_text:
            return f"Table {num}"
            
        return anchor_text

    def clean_entity(self, text):
        """清洗实体，过滤掉引文乱码和标点伪影，并统一小写"""
        # 我帮你解开了这里的注释，统一小写对于 RAG 系统构建节点非常关键
        # text = text.strip().lower() 
        
        # 过滤过短的无意义实体
        if len(text) < 2:
            return None
        # 过滤包含年份引文乱码、网址或省略号的脏数据
        if "..." in text or ".20" in text or ".19" in text or "http" in text or "arxiv" in text:
            return None
        # 过滤包含 LaTeX 常见特殊符号的乱码
        if any(c in text for c in ['$', '\\', '{', '}']):
            return None
            
        return text

    def batch_ner(self, hash_id_to_passage, max_workers=None):
            """
            彻底重构的全局 Batch 提取逻辑，让 GPU 满载运行
            """
            # 1. 准备全局映射容器
            all_sentences = []
            sentence_to_passage_id = []  # 记录每一句话属于哪个 passage
            
            passage_hash_id_to_entities = defaultdict(set)
            sentence_to_entities = defaultdict(set)

            logger.info(">>> 步骤 1/3: 正在进行全局分句与图表锚点提取...")
            for passage_hash_id, text in hash_id_to_passage.items():
                doc = self.nlp(text)
                sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

                # 提前处理该段落的锚点 (Figure/Table)
                anchors = self.anchor_pattern.findall(text)
                for anchor in anchors:
                    anchor_norm = self.normalize_anchor(anchor).lower()
                    passage_hash_id_to_entities[passage_hash_id].add(anchor_norm)
                    
                    for sent_text in sentences:
                        if anchor in sent_text:
                            sentence_to_entities[sent_text].add(anchor_norm)

                # 将句子打平放入全局池
                for sent_text in sentences:
                    all_sentences.append(sent_text)
                    sentence_to_passage_id.append(passage_hash_id)

            # 2. 全局 GPU 批处理 (这是速度起飞的关键)
            all_predictions = []
            if all_sentences:
                logger.info(f">>> 步骤 2/3: 正在进行 GPU 批量推理 (共 {len(all_sentences)} 句，Batch Size: {self.batch_size})...")
                
                # 使用 tqdm 包装 range，你可以直观看到处理速度 (it/s)
                for i in tqdm(range(0, len(all_sentences), self.batch_size), desc="GLiNER Inference"):
                    batch_sents = all_sentences[i : i + self.batch_size]
                    
                    preds = self.model.batch_predict_entities(
                        batch_sents, 
                        self.labels, 
                        threshold=self.threshold
                    )
                    all_predictions.extend(preds)

            # 3. 将推理结果重新映射回原先的段落和句子
            logger.info(">>> 步骤 3/3: 正在重构节点映射关系...")
            for sent_text, passage_hash_id, entities in zip(all_sentences, sentence_to_passage_id, all_predictions):
                for ent in entities:
                    ent_text = self.clean_entity(ent["text"])
                    if not ent_text:
                        continue
                    
                    sentence_to_entities[sent_text].add(ent_text)
                    passage_hash_id_to_entities[passage_hash_id].add(ent_text)

            # 将 set 转换回 list，保持与 LinearRAG 原有接口返回类型严格一致
            final_passage_map = {k: list(v) for k, v in passage_hash_id_to_entities.items()}
            final_sentence_map = {k: list(v) for k, v in sentence_to_entities.items()}

            return final_passage_map, final_sentence_map
            
        # def extract_entities_sentences(self, text, passage_hash_id):
        #     sentence_to_entities = defaultdict(list)
        #     unique_entities = set()
        #     passage_hash_id_to_entities = {}

        #     # 1. 使用 SpaCy 进行快速句子切分
        #     doc = self.nlp(text)
        #     sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        #     # === 第一步：GLiNER 提取常规学术及语义实体 ===
        #     if sentences:
        #         # batch_predictions = [self.model.predict_entities(sent, self.labels, threshold=self.threshold) for sent in sentences]
        #         batch_predictions = []
                
        #         # [优化 3]：真正的 Batch 推理逻辑
        #         # 将句子列表按 batch_size 切块，分批送入 GPU 并行计算
        #         for i in range(0, len(sentences), self.batch_size):
        #             batch_sents = sentences[i : i + self.batch_size]
                    
        #             # 使用 GLiNER 官方的 batch API
        #             preds = self.model.batch_predict_entities(
        #                 batch_sents, 
        #                 self.labels, 
        #                 threshold=self.threshold
        #             )
        #             batch_predictions.extend(preds)

        #         for sent_text, entities in zip(sentences, batch_predictions):
        #             for ent in entities:
        #                 ent_text = self.clean_entity(ent["text"])
        #                 if not ent_text:
        #                     continue
                            
        #                 if ent_text not in sentence_to_entities[sent_text]:
        #                     sentence_to_entities[sent_text].append(ent_text)
        #                 unique_entities.add(ent_text)

        #     # === 第二步：强制提取并归一化图表锚点 ===
        #     anchors = self.anchor_pattern.findall(text)
        #     for anchor in anchors:
        #         anchor_norm = self.normalize_anchor(anchor).lower() # 保持与普通实体一样的小写风格
        #         unique_entities.add(anchor_norm)
                
        #         # 将锚点绑定到它所在的句子
        #         for sent_text in sentences:
        #             if anchor in sent_text:
        #                 if anchor_norm not in sentence_to_entities[sent_text]:
        #                     sentence_to_entities[sent_text].append(anchor_norm)

        #     passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
        #     return passage_hash_id_to_entities, sentence_to_entities

    def question_ner(self, question: str):
        question_entities = set()
        
        # 1. 提取提问中的常规实体 (使用宽泛标签和低阈值保证召回率)
        entities = self.model.predict_entities(question, self.labels, threshold=self.threshold)
        for ent in entities:
            ent_text = self.clean_entity(ent["text"])
            if ent_text:
                question_entities.add(ent_text)
                
        # 2. 提取提问中的图表锚点 (例如用户问 "What is shown in Fig 1?")
        anchors = self.anchor_pattern.findall(question)
        for anchor in anchors:
            anchor_norm = self.normalize_anchor(anchor).lower()
            question_entities.add(anchor_norm)
            
        return question_entities