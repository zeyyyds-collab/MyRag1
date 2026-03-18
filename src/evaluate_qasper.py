import json
import os
import re
import string
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

def normalize_answer(s):
    """通用文本标准化，与 BookRAG 及 SQuAD 评测对齐"""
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

class EvaluatorQasper:
    def __init__(self, predictions_path, llm_model):
        self.predictions_path = predictions_path
        self.llm_model = llm_model 
        self.prediction_results = self.load_predictions()

    def load_predictions(self):
        with open(self.predictions_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def token_f1_score(self, prediction, ground_truth):
        """计算词级别的 F1 Score"""
        prediction_tokens = normalize_answer(prediction).split()
        ground_truth_tokens = normalize_answer(ground_truth).split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0: 
            return 0.0
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        return (2 * precision * recall) / (precision + recall)

    def get_accuracy(self, prediction, ground_truth):
        """子串包含计算 (Accuracy)"""
        norm_pred = normalize_answer(prediction)
        norm_ans = normalize_answer(ground_truth)
        if norm_ans and norm_ans in norm_pred:
            return 1.0
        return 0.0

    def parse_qasper_gold_answers(self, qa_info_list):
        """将 Qasper 复杂的专家标注列表解析为统一的纯文本答案列表"""
        if not isinstance(qa_info_list, list):
            return [str(qa_info_list)]
            
        parsed_answers = []
        for answer_info in qa_info_list:
            if isinstance(answer_info, dict):
                if answer_info.get("unanswerable", False):
                    parsed_answers.append("Not answerable")
                elif answer_info.get("extractive_spans"):
                    parsed_answers.append(", ".join(answer_info["extractive_spans"]))
                elif answer_info.get("free_form_answer"):
                    parsed_answers.append(answer_info["free_form_answer"])
                elif answer_info.get("yes_no") is True:
                    parsed_answers.append("Yes")
                elif answer_info.get("yes_no") is False:
                    parsed_answers.append("No")
            else:
                parsed_answers.append(str(answer_info))
                
        return parsed_answers if parsed_answers else ["Not answerable"]

    def extract_answer_with_llm(self, question, model_response, correct_answer):
        """
        核心：复刻 BookRAG 的 AnswerExtractor
        大模型不仅打分，还将冗长的回答浓缩为短答案，供后续严格 F1 计算使用
        """
        system_prompt = """You are an expert evaluator. Your task is to extract the core concise answer from the 'Model Response' and score it against the 'Correct Answer'.
        
        You MUST output your evaluation EXACTLY in the following format (including the colons):
        extracted results: <Extract only the core factual short answer from the Model Response. Do NOT include reasoning. If the model explicitly says it cannot answer or lacks information, output exactly "Not answerable">
        format: <extractive/abstractive/boolean/unanswerable>
        score: <1.0 if the Model Response semantics match the Correct Answer, else 0.0>
        """
        
        user_prompt = f"Question: {question}\nCorrect Answer: {correct_answer}\nModel Response: {model_response}"
        
        extracted_results = model_response # 默认回退到原答案
        pred_format = "Failed"
        score = 0.0
        
        try:
            response = self.llm_model.infer([
                {"role": "system", "content": system_prompt}, 
                {"role": "user", "content": user_prompt}
            ])
            
            # 解析 BookRAG 指定的结构化输出
            for line in response.strip().split("\n"):
                if ":" in line:
                    key, value = line.split(":", 1)
                    clean_key = key.strip().lower()
                    clean_value = value.strip()
                    
                    if clean_key == "extracted results":
                        extracted_results = clean_value
                    elif clean_key == "format":
                        pred_format = clean_value
                    elif clean_key == "score":
                        try:
                            score = float(clean_value)
                        except:
                            pass
        except Exception as e:
            logger.error(f"LLM Extraction failed: {e}")

        return extracted_results, pred_format, score

    def evaluate_sig_sample(self, idx, prediction):
        question = prediction.get("question", "")
        raw_pred_ans = prediction.get("raw_reasoning", "")
        raw_golds = prediction.get("gold_answer", [])
        
        parsed_golds = self.parse_qasper_gold_answers(raw_golds)
        
        # 默认取第一个金标准给大模型做参考提纯
        primary_gold = parsed_golds[0] if parsed_golds else "Not answerable"
        
        # 1. 提纯：利用 LLM 提取短答案和主观得分
        extracted_pred, pred_format, llm_score = self.extract_answer_with_llm(question, raw_pred_ans, primary_gold)
        
        best_f1 = 0.0
        best_acc = 0.0
        is_gold_answerable = False
        
        # 2. 规则算分：遍历所有的多专家标注，取最大值 (Max Pooling)
        for gold_str in parsed_golds:
            if gold_str.lower() not in ["unanswerable", "not answerable", "none", "null"]:
                is_gold_answerable = True
                
            # 特殊处理：双向无法回答
            if gold_str.lower() in ["not answerable", "unanswerable"] and extracted_pred.lower() in ["not answerable", "unanswerable"]:
                best_acc = max(best_acc, 1.0)
                best_f1 = max(best_f1, 1.0)
                continue

            acc = self.get_accuracy(extracted_pred, gold_str)
            best_acc = max(best_acc, acc)

            f1 = self.token_f1_score(extracted_pred, gold_str)
            best_f1 = max(best_f1, f1)
                
        return idx, best_acc, best_f1, llm_score, extracted_pred, pred_format, parsed_golds, is_gold_answerable

    def evaluate(self, max_workers):
        acc_scores = [0.0] * len(self.prediction_results)
        f1_scores = [0.0] * len(self.prediction_results)
        llm_scores = [0.0] * len(self.prediction_results)
        answerable_flags = [False] * len(self.prediction_results)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.evaluate_sig_sample, idx, pred): idx 
                for idx, pred in enumerate(self.prediction_results)
            }

            pbar = tqdm(total=len(futures), desc="Evaluating Qasper (BookRAG mode)", unit="sample")
            completed = 0
            
            for future in as_completed(futures):
                idx, acc, f1, llm_score, extracted_pred, pred_format, parsed_golds, is_ans = future.result()
                
                acc_scores[idx] = acc
                f1_scores[idx] = f1
                llm_scores[idx] = llm_score
                answerable_flags[idx] = is_ans
                
                # 按照 BookRAG 的格式回写字典
                self.prediction_results[idx]["extracted_res"] = extracted_pred
                self.prediction_results[idx]["pred_format"] = pred_format
                self.prediction_results[idx]["llm_score"] = llm_score
                self.prediction_results[idx]["qasper_acc"] = acc
                self.prediction_results[idx]["qasper_f1"] = f1
                self.prediction_results[idx]["parsed_golds"] = parsed_golds
                
                completed += 1
                pbar.set_postfix({'F1': f'{sum(f1_scores)/completed:.3f}', 'LLM': f'{sum(llm_scores)/completed:.3f}'})
                pbar.update(1)
            pbar.close()

        # ---------------- 全局统计 ----------------
        avg_acc = np.mean(acc_scores) if len(acc_scores) > 0 else 0.0
        avg_f1 = np.mean(f1_scores) if len(f1_scores) > 0 else 0.0
        avg_llm = np.mean(llm_scores) if len(llm_scores) > 0 else 0.0

        # ---------------- Answerable 统计 ----------------
        ans_acc_list = [acc for acc, flag in zip(acc_scores, answerable_flags) if flag]
        ans_f1_list = [f1 for f1, flag in zip(f1_scores, answerable_flags) if flag]
        ans_llm_list = [llm for llm, flag in zip(llm_scores, answerable_flags) if flag]
        
        ans_avg_acc = np.mean(ans_acc_list) if len(ans_acc_list) > 0 else 0.0
        ans_avg_f1 = np.mean(ans_f1_list) if len(ans_f1_list) > 0 else 0.0
        ans_avg_llm = np.mean(ans_llm_list) if len(ans_llm_list) > 0 else 0.0

        logger.info("--------------------------------------")
        logger.info(f"Total samples: {len(acc_scores)}")
        logger.info(f"Avg acc: {avg_acc:.6f}")
        logger.info(f"Avg f1: {avg_f1:.6f}")
        logger.info(f"Avg llm_score: {avg_llm:.6f}")
        
        logger.info("------- Answerable answer result --------")
        logger.info(f"Total answerable samples: {len(ans_acc_list)}")
        logger.info(f"Avg acc: {ans_avg_acc:.6f}")
        logger.info(f"Avg f1: {ans_avg_f1:.6f}")
        logger.info(f"Avg llm_score: {ans_avg_llm:.6f}")
        
        # 1. 覆盖保存原始文件
        with open(self.predictions_path, "w", encoding="utf-8") as f:
            json.dump(self.prediction_results, f, ensure_ascii=False, indent=4)
        
        # 2. 保存得分汇总（与 BookRAG *.score.json 格式对齐）
        score_dict = {
            "Avg acc": avg_acc,
            "Avg f1": avg_f1,
            "Avg llm_score": avg_llm,
            "Total samples": len(acc_scores),
            "Answerable Avg acc": ans_avg_acc,
            "Answerable Avg f1": ans_avg_f1,
            "Answerable Avg llm_score": ans_avg_llm
        }
        with open(os.path.join(os.path.dirname(self.predictions_path), "evaluation_results.json"), "w", encoding="utf-8") as f:
            json.dump(score_dict, f, ensure_ascii=False, indent=4)
            
        return avg_acc, avg_f1