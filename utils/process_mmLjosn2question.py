import json
import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="将问答 JSON 按 PDF 文件名拆分到各文件夹")
    parser.add_argument("--input_json", 
                        default="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/data/qasper_grouped.json",
                        help="包含所有问答条目的 JSON 文件路径（字典格式，键为PDF文件名）")
    parser.add_argument("--output_root", 
                        default="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/chunk_output",
                        help="目标根目录，例如 test_output")
    args = parser.parse_args()

    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, dict):
        print("错误：输入 JSON 应为字典格式（键为PDF文件名，值为问答列表）")
        sys.exit(1)

    os.makedirs(args.output_root, exist_ok=True)

    processed_count = 0
    for pdf_name, qa_list in data.items():
        if not isinstance(qa_list, list):
            print(f"警告：键 '{pdf_name}' 的值不是列表，跳过")
            continue

        # 去掉 .pdf 后缀，得到与 batch_etl_caption 一致的文件夹名
        folder_name = os.path.splitext(pdf_name)[0]  # 移除扩展名
        folder_path = os.path.join(args.output_root, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        output_file = os.path.join(folder_path, "questions.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(qa_list, f, ensure_ascii=False, indent=4)

        print(f"已写入 {len(qa_list)} 条记录到 {output_file}")
        processed_count += 1

    print(f"\n🎉 处理完成！共生成 {processed_count} 个 questions.json 文件。")

if __name__ == "__main__":
    main()