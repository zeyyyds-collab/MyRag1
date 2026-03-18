import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import spacy
from collections import defaultdict
from gliner import GLiNER
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ==========================================
# 引擎 1: GLiNER (动态标签零样本抽取)
# ==========================================
class GlinerExtractor:
    def __init__(self, model_name="urchade/gliner_large"):
        logger.info(f"Loading GLiNER model: {model_name}")
        self.model = GLiNER.from_pretrained(model_name)
        
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        
        self.labels = [
            "Task", "Method", "Model", "Metric", "Action","Component",
            "Dataset", "Person", "Organization", "Location", "Concept", 
        ]

        # self.labels = [
        #     # 1. 名词性/实体性 (捕获 BERT, GLUE, benchmark)
        #     "Entity", "Concept", "Term", "Keyword", "Noun",
            
        #     # 2. 动词性/操作性 (捕获 compare, pretraining, evaluate)
        #     "Action", "Process", "Verb", "Operation",
            
        #     # 3. 属性/特征/指标 (捕获 performance, large, state-of-the-art)
        #     "Attribute", "Property", "Metric", "Feature", "Adjective"
        # ]

    def batch_ner(self, hash_id_to_passage):
        passage_hash_id_to_entities = {}
        sentence_to_entities = defaultdict(list)
        
        for passage_hash_id, text in hash_id_to_passage.items():
            single_passage_hash_id_to_entities, single_sentence_to_entities = self._extract(text, passage_hash_id)
            passage_hash_id_to_entities.update(single_passage_hash_id_to_entities)
            
            for sent, ents in single_sentence_to_entities.items():
                for e in ents:
                    if e not in sentence_to_entities[sent]:
                        sentence_to_entities[sent].append(e)
                        
        return passage_hash_id_to_entities, sentence_to_entities
            
    def _extract(self, text, passage_hash_id):
        single_sentence_to_entities = defaultdict(list)
        unique_entities = set()
        passage_hash_id_to_entities = {}
        
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        
        if sentences:
            batch_predictions = [self.model.predict_entities(sent, self.labels, threshold=0.2) for sent in sentences]            
            for sent_text, entities in zip(sentences, batch_predictions):
                for ent in entities:
                    ent_text = ent["text"].strip()
                    if len(ent_text) < 2 or ent_text.isnumeric():
                        continue
                    if ent_text not in single_sentence_to_entities[sent_text]:
                        single_sentence_to_entities[sent_text].append(ent_text)
                    unique_entities.add(ent_text)
                    
        passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
        return passage_hash_id_to_entities, single_sentence_to_entities

    def question_ner(self, question: str):
        entities = self.model.predict_entities(question, self.labels, threshold=0.2)
        question_entities = set()
        for ent in entities:
            ent_text = ent["text"].strip().lower()
            if len(ent_text) < 2 or ent_text.isnumeric():
                continue
            question_entities.add(ent_text)
        return question_entities

# ==========================================
# 引擎 2: SciSpacy (SciBERT 学术领域特化)
# ==========================================
class SciSpacyExtractor:
    def __init__(self, model_name="en_core_sci_scibert"):
        logger.info(f"Loading SciSpacy model: {model_name}")
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.error(f"Model '{model_name}' not found. Please install it first.")
            raise

    def batch_ner(self, hash_id_to_passage):
        passage_hash_id_to_entities = {}
        sentence_to_entities = defaultdict(list)
        
        for passage_hash_id, text in hash_id_to_passage.items():
            doc = self.nlp(text)
            unique_entities = set()
            
            for sent in doc.sents:
                sent_text = sent.text.strip()
                if not sent_text:
                    continue
                
                for ent in sent.ents:
                    ent_text = ent.text.strip()
                    if len(ent_text) < 2 or ent_text.isnumeric():
                        continue
                    if ent_text not in sentence_to_entities[sent_text]:
                        sentence_to_entities[sent_text].append(ent_text)
                    unique_entities.add(ent_text)
                    
            passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
            
        return passage_hash_id_to_entities, sentence_to_entities

    def question_ner(self, question: str):
        doc = self.nlp(question)
        question_entities = set()
        for ent in doc.ents:
            ent_text = ent.text.strip().lower()
            if len(ent_text) < 2 or ent_text.isnumeric():
                continue
            question_entities.add(ent_text)
        return question_entities

# ================= 运行对比测试 =================
def run_evaluation():
    sample_text = """
    Title: Cloze-driven Pretraining of Self-attention Networks.
    Authors: Alexei Baevski, Sergey Edunov, Yinhan Liu, Luke Zettlemoyer, Michael Auli.
    Affiliations: Facebook AI Research Menlo Park, CA and Seattle, WA.
    Publication Venue: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing.
    Abstract: We present a new approach for pretraining a bi-directional transformer model. 
    Experiments demonstrate large performance gains on GLUE and new state of the art results on NER as well as constituency parsing benchmarks, consistent with BERT and CNN Large.
    """
    hash_id_to_passage = {"passage_001": sample_text.strip()}
    question = "How does the performance of BERT compare to CNN Large on the GLUE benchmark?"

    # 初始化提取器
    gliner_ner = GlinerExtractor("urchade/gliner_large")
    scispacy_ner = SciSpacyExtractor("en_core_sci_scibert")

    print("\n" + "="*60)
    print(">>> 阶段 1: 文档级实体抽取对比 (Document Level)")
    print("="*60)
    
    gl_passage_res, _ = gliner_ner.batch_ner(hash_id_to_passage)
    sci_passage_res, _ = scispacy_ner.batch_ner(hash_id_to_passage)
    
    print(f"[GLiNER 提取结果]:\n{gl_passage_res['passage_001']}\n")
    print(f"[SciBERT 提取结果]:\n{sci_passage_res['passage_001']}\n")

    print("="*60)
    print(">>> 阶段 2: 查询级实体抽取对比 (Query Level)")
    print("="*60)
    
    gl_q_ents = gliner_ner.question_ner(question)
    sci_q_ents = scispacy_ner.question_ner(question)
    
    print(f"[问题]: {question}")
    print(f"[GLiNER 查询种子]: {gl_q_ents}")
    print(f"[SciBERT 查询种子]: {sci_q_ents}")

if __name__ == "__main__":
    run_evaluation()