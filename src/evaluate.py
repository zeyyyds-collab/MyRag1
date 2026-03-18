
import json
import os
import re
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging
logger = logging.getLogger(__name__)
from collections import Counter
def normalize_answer(s):
    """
    标准化答案文本：转小写、去除标点、去除冠词、多余空格
    适用于所有英文数据集的通用文本清理
    """
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

class Evaluator:
    def __init__(self, llm_model, predictions_path):
        self.llm_model = llm_model
        self.predictions_path = predictions_path
        self.prediction_results = self.load_predictions()

    def load_predictions(self):
        with open(self.predictions_path, 'r', encoding='utf-8') as f:
            prediction_results = json.load(f)
        return prediction_results
    
    def calculate_llm_accuracy(self, question, pre_answer, gold_ans):
        # 1. 拦截预处理后为空的无效回答（例如预测结果仅为 "**" 或 "。"）
        if not normalize_answer(pre_answer):
            return 0.0, "Rejected: The generated answer is empty or contains only punctuation."
            
        # 2. 拦截大模型常见的显式拒答模板
        reject_phrases = [
            "does not contain the answer", "not provided", "cannot be answered", 
            "insufficient information", "i don't know", "is not mentioned"
        ]
        pre_answer_lower = str(pre_answer).lower()
        if any(phrase in pre_answer_lower for phrase in reject_phrases) and len(str(gold_ans).strip()) > 0:
            return 0.0, "Rejected: The model explicitly refused to answer or stated insufficient information."

        # 3. 通用的语义等价性评测 Prompt，增加思考过程的要求
        system_prompt = "You are an expert evaluator for Machine Reading Comprehension and QA tasks. You evaluate generously based on factual accuracy."
        user_prompt = f"""Evaluate if the Generated Answer is correct by comparing it with the Gold Answer based on the Question.
        
        Question: {question}
        Gold Answer: {gold_ans}
        Generated Answer: {pre_answer}

        Universal Evaluation Rules:
        1. Semantic Equivalence: If the Generated Answer conveys the same core fact, entity, or concept as the Gold Answer, it is correct.
        2. Format & Unit Independence: Ignore differences in units, abbreviations, scaling (e.g., thousands vs K, millions vs M vs Billions), or symbols (e.g., "+" vs "with").
        3. Length Discrepancy: The Generated Answer may be a short extraction (just the entity) or a long descriptive sentence. Both are correct as long as the core truth matches.
        4. Extraneous Information: If the Generated Answer contains additional correct context alongside the exact answer, it is still correct.

        You MUST respond strictly in the following exact format:
        Reasoning: <Provide 1-2 short sentences explaining why the generated answer matches or does not match the gold answer based on the rules>
        Judgment: <correct or incorrect>
        """
        try:
            response = self.llm_model.infer([
                {"role": "system", "content": system_prompt}, 
                {"role": "user", "content": user_prompt}
            ])
            
            score = 0.0
            reasoning = response.strip()
            
            # 解析推理过程和最终判定
            if "Judgment:" in response:
                parts = response.split("Judgment:")
                reasoning = parts[0].replace("Reasoning:", "").strip()
                judgment = parts[1].strip().lower()
                
                if "correct" in judgment and "incorrect" not in judgment:
                    score = 1.0
            else:
                # 兼容大模型没有严格遵守格式的情况
                response_lower = response.lower()
                if "correct" in response_lower and "incorrect" not in response_lower:
                    score = 1.0
                    
            return score, reasoning
            
        except Exception as e:
            logger.error(f"LLM Evaluation failed: {e}")
            return 0.0, f"Evaluation API failed with error: {str(e)}"

    def calculate_contain(self, pre_answers, gold_ans):
        if pre_answers is None or str(pre_answers).strip() == "":
            return 0.0            
        if gold_ans is None or str(gold_ans).strip() == "":
            return 0.0
            
        # 拦截拒答
        reject_phrases = [
            "does not contain the answer", "not provided", "cannot be answered", 
            "insufficient information", "i don't know", "is not mentioned"
        ]
        if any(phrase in str(pre_answers).lower() for phrase in reject_phrases):
            return 0.0

        s1 = normalize_answer(pre_answers)
        s2 = normalize_answer(gold_ans)
        
        # 拦截空串导致匹配任意文本的漏洞
        if not s1 or not s2:
            return 0.0
        
        # 1. 基础检查：双向子串包含，加上长度保护
        if (len(s1) > 2 and s1 in s2) or (len(s2) > 2 and s2 in s1):
            return 1.0
            
        # 2. 进阶检查：Token 级别覆盖率 (通用 F1/Recall 逻辑)
        tokens1 = set(s1.split())
        tokens2 = set(s2.split())
        
        if not tokens1 or not tokens2:
            return 0.0
            
        common_tokens = tokens1.intersection(tokens2)
        
        # 定义动态阈值
        threshold1 = 1.0 if len(tokens1) <= 2 else 0.5
        threshold2 = 1.0 if len(tokens2) <= 2 else 0.5
        
        if len(tokens2) > 0 and len(common_tokens) / len(tokens2) >= threshold2:
            return 1.0
        if len(tokens1) > 0 and len(common_tokens) / len(tokens1) >= threshold1:
            return 1.0
            
        return 0.0
            
    def evaluate_sig_sample(self, idx, prediction):
        question = prediction.get("question", "")
        pre_answer = prediction["pred_answer"]
        gold_ans = prediction["gold_answer"]
        
        # 获取 LLM 得分及其思考过程
        llm_acc, llm_reasoning = self.calculate_llm_accuracy(question, pre_answer, gold_ans)
        contain_acc = self.calculate_contain(pre_answer, gold_ans)
        
        return idx, llm_acc, contain_acc, llm_reasoning

    def evaluate(self, max_workers):
        llm_scores = [0.0] * len(self.prediction_results)
        contain_scores = [0.0] * len(self.prediction_results)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.evaluate_sig_sample, idx, pred): idx 
                for idx, pred in enumerate(self.prediction_results)
            }

            completed = 0
            total_llm_score = 0.0
            total_contain_score = 0.0
            pbar = tqdm(total=len(futures), desc="Evaluating samples", unit="sample")
            
            for future in as_completed(futures):
                # 解包接收包含 llm_reasoning 在内的 4 个返回值
                idx, llm_acc, contain_acc, llm_reasoning = future.result()
                
                llm_scores[idx] = llm_acc
                contain_scores[idx] = contain_acc
                
                # 将结果写入结果字典中
                self.prediction_results[idx]["llm_accuracy"] = llm_acc
                self.prediction_results[idx]["contain_accuracy"] = contain_acc
                self.prediction_results[idx]["llm_reasoning"] = llm_reasoning
                
                total_llm_score += llm_acc
                total_contain_score += contain_acc
                completed += 1
                
                current_llm_acc = total_llm_score / completed
                current_contain_acc = total_contain_score / completed
                
                pbar.set_postfix({
                    'LLM_Acc': f'{current_llm_acc:.3f}',
                    'Contain_Acc': f'{current_contain_acc:.3f}'
                })
                pbar.update(1)
            pbar.close()

        llm_accuracy = sum(llm_scores) / len(llm_scores) if len(llm_scores) > 0 else 0
        contain_accuracy = sum(contain_scores) / len(contain_scores) if len(contain_scores) > 0 else 0

        logger.info(f"Evaluation Results:")
        logger.info(f"  LLM Accuracy: {llm_accuracy:.4f} ({sum(llm_scores)}/{len(llm_scores)})")
        logger.info(f"  Contain Accuracy: {contain_accuracy:.4f} ({sum(contain_scores)}/{len(contain_scores)})")
        
        with open(self.predictions_path, "w", encoding="utf-8") as f:
            json.dump(self.prediction_results, f, ensure_ascii=False, indent=4)
        
        with open(os.path.join(os.path.dirname(self.predictions_path), "evaluation_results.json"), "w", encoding="utf-8") as f:
            json.dump({"llm_accuracy": llm_accuracy, "contain_accuracy": contain_accuracy}, f, ensure_ascii=False, indent=4)
            
        return llm_accuracy, contain_accuracy