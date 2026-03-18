# import json
# import fitz  # PyMuPDF
# import os

# # 1. 原始 PDF 的路径
# pdf_path = "/home/ljy/task/MyLinear/BookRAG-main/dataset/2311.16502v3.pdf"
# # 2. MinerU 解析出来的 _middle.json 路径
# json_path = "/home/ljy/task/MyLinear/BookRAG-main/dataset/output/2311.16502v3/auto/2311.16502v3_middle.json"
# # 3. 存放新图片的目录 (直接存在 MinerU 原本的 images 文件夹下)
# output_image_dir = "/home/ljy/task/MyLinear/BookRAG-main/dataset/output1/2311.16502v3/images"
# # ===========================================

# import json
# import fitz  # PyMuPDF
# import os

# def expand_bbox(bbox, margin=30):
#     """将 bbox 向外扩展一定的边距，用于检测邻近元素"""
#     return [bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin]

# def is_intersect(box1, box2):
#     """检测两个 bbox 是否相交"""
#     return not (box1[2] < box2[0] or box1[0] > box2[2] or box1[3] < box2[1] or box1[1] > box2[3])

# def general_merge_complex_layouts(pdf_path, json_path, output_dir, margin=40):
#     """通用多模态复杂版面聚合器"""
#     with open(json_path, 'r', encoding='utf-8') as f:
#         middle_data = json.load(f)
    
#     doc = fitz.open(pdf_path)
#     os.makedirs(output_dir, exist_ok=True)
#     merged_count = 0

#     for page_data in middle_data.get('pdf_info', []):
#         page_num = page_data.get('page_idx', 0)
#         blocks = page_data.get('para_blocks', [])
        
#         # 1. 收集页面上所有具有视觉意义的块 (图片、表格、或者你认为需要合并的特殊文本)
#         # 这里以合并相邻的 image 为例，如果排版极度复杂，你也可以把紧贴图片的 text 纳入聚类
#         target_blocks = [b for b in blocks if b.get('type') in ['image', 'table']]
#         if len(target_blocks) < 2:
#             continue

#         # 2. 空间连通性聚类 (并查集思想)
#         clusters = []
#         for block in target_blocks:
#             bbox = block.get('bbox_fs') or block.get('bbox')
#             if not bbox: continue
            
#             expanded_bbox = expand_bbox(bbox, margin)
#             merged_into_cluster = False
            
#             # 寻找可以合并的簇
#             for cluster in clusters:
#                 # 如果当前框扩展后，与簇内任意一个元素的扩展框相交，则加入该簇
#                 if any(is_intersect(expanded_bbox, expand_bbox(c_block['bbox'], margin)) for c_block in cluster):
#                     cluster.append({'block': block, 'bbox': bbox})
#                     merged_into_cluster = True
#                     break
            
#             if not merged_into_cluster:
#                 clusters.append([{'block': block, 'bbox': bbox}])

#         # 3. 截取合并后的复杂大图
#         for i, cluster in enumerate(clusters):
#             # 只有当簇内包含多个元素时才需要重新截图
#             if len(cluster) > 1:
#                 # 计算覆盖整个簇的最大外接矩形
#                 min_x = min(item['bbox'][0] for item in cluster)
#                 min_y = min(item['bbox'][1] for item in cluster)
#                 max_x = max(item['bbox'][2] for item in cluster)
#                 max_y = max(item['bbox'][3] for item in cluster)
                
#                 rect = fitz.Rect(min_x, min_y, max_x, max_y)
#                 page = doc[page_num]
#                 pix = page.get_pixmap(clip=rect, dpi=300)
                
#                 out_filename = f"Complex_Layout_P{page_num+1}_Cluster{i}.png"
#                 out_path = os.path.join(output_dir, out_filename)
#                 pix.save(out_path)
#                 merged_count += 1
#                 print(f"✅ [通用聚类] 第 {page_num+1} 页成功合并 {len(cluster)} 个碎片，保存为 {out_filename}")

#     print(f"\n🎉 处理完毕！共生成了 {merged_count} 张复合大图。")
#     doc.close()

# # 使用示例
# # general_merge_complex_layouts("your_pdf.pdf", "middle.json", "output_images_dir")
# if __name__ == "__main__":

#     general_merge_complex_layouts(pdf_path=pdf_path, json_path=json_path, output_dir=output_image_dir)


import re

import fitz  # PyMuPDF
import base64
import io
import time
from PIL import Image
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# 配置本地 vLLM 服务地址
client = OpenAI(
    base_url="http://localhost:8008/v1",
    api_key="EMPTY"
)

# 模型名称需要与 run_vllm.sh 中的 --served-model-name 保持一致
MODEL_NAME = "local-model"

def pdf_page_to_base64(pdf_document, page_num, zoom=2.0):
    """将 PDF 的单页渲染为高质量图像并转为 Base64"""
    page = pdf_document.load_page(page_num)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def parse_single_page(page_num, base64_image):
    """向 vLLM 发送单页解析请求"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": "你是一个专业的学术文档解析引擎。请提取这张图片中的文本、图表信息和 LaTeX 数学公式，并输出纯净的 Markdown 格式。严禁输出任何 <|LOC_xxx|> 格式的坐标标签。严禁重复相同的句子或公式。直接输出内容，不要废话。"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=2048,
            frequency_penalty=1.0,  # 核心救命参数：惩罚频繁出现的词，打破死循环
            presence_penalty=0.5    # 鼓励模型谈论新的话题
        )
        
        raw_text = response.choices[0].message.content
        # 暴力洗掉所有 LOC 坐标
        clean_text = re.sub(r'<\|LOC_\d+\|>', '', raw_text)
        
        return page_num, clean_text
    except Exception as e:
        return page_num, f"解析失败: {str(e)}"


def process_full_pdf(pdf_path, output_markdown_path, max_workers=4):
    """主函数：并发处理整本 PDF"""
    print(f"正在打开 PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"总页数: {total_pages} 页")

    # 预先将所有页面转为 Base64（这一步在 CPU 上很快，没必要并发）
    print("正在提取页面图像...")
    page_images = {}
    for i in tqdm(range(total_pages)):
        page_images[i] = pdf_page_to_base64(doc, i)
    doc.close()

    results = {}
    print(f"开始并发请求 vLLM 接口 (并发数: {max_workers})...")
    start_time = time.time()
    
    # 使用线程池并发发送 API 请求
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_page = {
            executor.submit(parse_single_page, i, page_images[i]): i 
            for i in range(total_pages)
        }
        
        # 收集结果并显示进度
        for future in tqdm(as_completed(future_to_page), total=total_pages):
            page_num, markdown_content = future.result()
            results[page_num] = markdown_content

    end_time = time.time()
    print(f"解析完成！耗时: {end_time - start_time:.2f} 秒")

    # 按页码顺序拼接最终的 Markdown
    print(f"正在将结果保存至: {output_markdown_path}")
    with open(output_markdown_path, "w", encoding="utf-8") as f:
        for i in range(total_pages):
            f.write(f"\n\n\n\n")
            f.write(results[i])
            f.write(f"\n\n\n\n")
            f.write("---\n")
            
    print("全部处理完毕。")

if __name__ == "__main__":
    # 替换为你实际的 PDF 路径
    
    pdf_path = "/home/ljy/task/MyLinear/BookRAG-main/dataset/2311.16502v3.pdf"
    # 2. MinerU 解析出来的 _middle.json 路径
    json_path = "/home/ljy/task/MyLinear/BookRAG-main/dataset/output/2311.16502v3/auto/2311.16502v3_middle.json"
    # 3. 存放新图片的目录 (直接存在 MinerU 原本的 images 文件夹下)
    output_image_dir = "/home/ljy/task/MyLinear/BookRAG-main/dataset/output1/2311.16502v3/2311.16502v3.md"
    # ===========================================

    # 并发数设置：对于 0.9B 的模型和 A6000 显卡，可以先设为 4 或 8 跑一下看看显存占用和吞吐量
    process_full_pdf(pdf_path, output_image_dir, max_workers=8)