import json
import os
from pathlib import Path

def group_questions_by_doc(json_input_path: str, json_output_path: str):
    """
    按文档名称分组JSON中的问题条目
    :param json_input_path: 原始JSON文件路径（包含所有问题的列表）
    :param json_output_path: 分组后保存的JSON文件路径
    """
    # 1. 读取原始JSON文件
    try:
        with open(json_input_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        if not isinstance(raw_data, list):
            raise ValueError("原始JSON必须是列表格式！")
        print(f"✅ 成功读取原始数据，共{len(raw_data)}个问题条目")
    except FileNotFoundError:
        print(f"❌ 错误：未找到文件 {json_input_path}")
        return
    except json.JSONDecodeError:
        print(f"❌ 错误：{json_input_path} 不是合法的JSON格式")
        return
    except Exception as e:
        print(f"❌ 读取文件失败：{str(e)}")
        return

    # 2. 按文档名称分组（优先用doc_id，无则从doc_path提取）
    grouped_data = {}
    for item in raw_data:
        # 优先取doc_id作为分组键
        if "doc_id" in item and item["doc_id"]:
            doc_name = item["doc_id"].strip()
        # 若没有doc_id，从doc_path提取文件名
        elif "doc_path" in item and item["doc_path"]:
            doc_name = os.path.basename(item["doc_path"]).strip()
        else:
            print(f"⚠️ 跳过无文档标识的条目：{item}")
            continue

        # 将当前条目添加到对应文档的列表中
        if doc_name not in grouped_data:
            grouped_data[doc_name] = []
        grouped_data[doc_name].append(item)

    # 3. 保存分组后的结果
    try:
        # 美化JSON格式，方便阅读
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(grouped_data, f, ensure_ascii=False, indent=4)
        print(f"✅ 分组完成！结果已保存到：{json_output_path}")
        # 打印分组统计信息
        print("\n📊 分组统计：")
        for doc_name, items in grouped_data.items():
            print(f"  {doc_name}: {len(items)}个问题")
    except Exception as e:
        print(f"❌ 保存文件失败：{str(e)}")
        return

# ===================== 配置项（根据你的路径修改） =====================
if __name__ == "__main__":
    # 原始JSON文件路径（你的MMLongBench.json路径）
    # INPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/MMLongBench-Doc/dataset/MMLongBench.json"
    # # 分组后保存的路径
    # OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/MMLongBench-Doc/dataset/MMLongBench_grouped.json"
    
    INPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/data/qasper.json"
    OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/data/qasper_grouped.json"

    # 执行分组
    group_questions_by_doc(INPUT_JSON, OUTPUT_JSON)