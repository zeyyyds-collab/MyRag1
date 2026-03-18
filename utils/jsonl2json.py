import json
import uuid
import re

def convert_jsonl_to_target_format(input_file, output_file, dataset_name="test"):
    converted_data = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                # 1. 清洗数据：去除行首可能存在的 这种标记 
                # 使用正则表达式匹配并替换掉 
                clean_line = re.sub(r'^\\s*', '', line)
                
                # 2. 解析 JSON
                # 如果你的原始数据里有单引号，json.loads 会报错。
                # 这种情况下通常需要先确保原始文件是双引号。
                item = json.loads(clean_line)
                
                # 3. 构造目标格式
                unique_id = f"{dataset_name}_{uuid.uuid4().hex}"
                new_item = {
                    "id": unique_id,
                    "source": dataset_name,
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "question_type": item.get("type", ""),
                    "evidence": item.get("evidence", "")
                }
                converted_data.append(new_item)
                
            except json.JSONDecodeError as e:
                print(f"跳过第 {line_num} 行，解析出错: {e}")
                print(f"错误行内容: {line}")
                continue
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)
    print(f"转换完成！成功转换 {len(converted_data)} 条数据。")

# 执行
convert_jsonl_to_target_format(
    '/home/ljy/task/MyLinear/LinearRAG-main/dataset/test/questions.jsonl', 
    '/home/ljy/task/MyLinear/LinearRAG-main/dataset/test/questions.json'
)