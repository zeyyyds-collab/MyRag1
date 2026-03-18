import json
import os
import re

def fix_modal_paths_in_chunks(input_dir, output_dir=None):
    """
    修正 input_dir 下所有 chunks.json 文件中 modal_path 的重复 /image 路径。
    
    Args:
        input_dir: 包含 chunks.json 文件的根目录
        output_dir: 输出目录（可选，如果为 None 则在原地修改）
    """
    if not os.path.exists(input_dir):
        print(f"错误：输入目录 {input_dir} 不存在")
        return
    
    # 如果未指定输出_dir，则在原地修改
    if output_dir is None:
        output_dir = input_dir
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 历所有子目录和文件
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file == "chunks.json":
                input_path = os.path.join(root, file)
                # 构建输出路径
                relative_path = os.path.relpath(input_path, input_dir)
                output_path = os.path.join(output_dir, relative_path)
                
                # 确保output目录存在
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                try:
                    # 读取JSON文件
                    with open(input_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # 修正每个 chunk的 modal_path
                    for chunk in data:
                        if chunk.get("type") in ["image", "table"] and chunk.get("modal_path"):
                            # 使用正则表达式匹配并替换重复的 /image/
                            # 示例：/home/ljy/workspace/.../auto/image/image/b6ab7e71f7ec8d1189124211f1e19ca7da50908643d7af07331ee0b173e95939.jpg
                            # 改为：/home/ljy/workspace/.../auto/image/b6ab7e71f7ec8d1189124211f1e19ca7da50908643d7af07331ee0b173e95939.jpg
                            fixed_path = re.sub(r'(/images){2}', '/images', chunk["modal_path"])
                            chunk["modal_path"] = fixed_path
                    
                    # 写入修正后的的文件
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=4)
                    
                    print(f"✅ 已修正：{input_path}")
                    
                except Exception as e:
                    print(f"❌ 处理 {input_path} 时发生异常：{e}")

# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 方案一：在原地修改（推荐）
    fix_modal_paths_in_chunks("/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/chunk_output copy")
    
    # 方案二：复制到新目录（安全备份）
    # fix_modal_paths_in_chunks("/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/chunk_output", "/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/chunk_output_fixed")