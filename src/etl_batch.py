import json
import os
import re
import base64
import argparse
import time
import glob
from openai import OpenAI

# ================= ⚙️ 固定配置区域 =================
VLM_BASE_URL = "http://localhost:8008/v1"
VLM_MODEL_NAME = "local-model"
VLM_API_KEY = "EMPTY"
MIN_CHUNK_CHARS = 800  # 最小段落字符数

client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_BASE_URL)
# ==================================================

def encode_image(path):
    """将图片文件转为 base64 编码"""
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def clean_text(text):
    """简单的文本清理函数：合并多余空格、保留段落空行"""
    if not text:
        return ""
    import re
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

def call_vlm(prompt, image_base64=None):
    """调用 VLM 模型生成描述"""
    messages = [{"role": "user", "content": []}]
    if image_base64:
        messages[0]["content"].append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
        })
    messages[0]["content"].append({"type": "text", "text": prompt})

    try:
        response = client.chat.completions.create(
            model=VLM_MODEL_NAME,
            messages=messages,
            max_tokens=1024,
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [错误] 大模型调用失败: {e}")
        return "大模型描述生成失败"

def extract_captions_from_item(item):
    """从 item 中提取可能的图注/表注文本"""
    captions = []
    keys_to_check = ("caption", "image_caption", "img_caption", "img_footnote", "table_caption", "table_footnote")
    for key in keys_to_check:
        val = item.get(key)
        if val:
            if isinstance(val, list):
                captions.extend([str(v).strip() for v in val if str(v).strip()])
            elif isinstance(val, str) and val.strip():
                captions.append(val.strip())
    return "\n".join(captions).strip()

def is_sentence_end(text):
    """判断文本是否以句号、问号、叹号等结尾"""
    text = text.strip()
    if not text:
        return False
    return bool(re.search(r'[.!?。！？][”"’\'\)\]]*$', text))

def get_nearest_context(chunks, start_idx, direction="prev"):
    """获取最近的文本块内容作为上下文"""
    step = -1 if direction == "prev" else 1
    idx = start_idx + step
    while 0 <= idx < len(chunks):
        if chunks[idx]["type"] == "text":
            return chunks[idx]["content"]
        idx += step
    return "（无上下文信息）"

def transform_to_optimal_chunks(input_content_list_path, output_json_path, image_base_dir):
    """
    核心处理函数：读取 content_list.json，生成逻辑块并调用 VLM 生成描述，
    最后将结果写入 output_json_path。
    """
    if not os.path.exists(input_content_list_path):
        print(f"错误：未找到文件 {input_content_list_path}")
        return

    with open(input_content_list_path, 'r', encoding='utf-8') as f:
        raw_list = json.load(f)

    # ================= 阶段零：构建全局元数据超级节点 =================
    print("正在提取文档全局元数据 (Doc-Meta Node) 与去重打标...")
    blocks_text_for_llm = ""
    for i, item in enumerate(raw_list):
        if item.get("page_idx", 0) <= 1:
            content = item.get("text") or item.get("latex") or ""
            itype = item.get("type", "")
            if content.strip() and itype in ["text", "title", "discarded"]:
                blocks_text_for_llm += f"[{i}] {content.strip()}\n"

    meta_prompt = f"""You are a versatile document parsing expert. Whether it's academic papers, news articles, or industry reports, you can accurately extract core metadata.
Please read the following text blocks extracted from the document header (each block is prefixed with a unique index in brackets, e.g., [0]) and extract structured metadata. Output strictly in JSON format without any additional text, code fences, or explanations.

[Task 1: Extract metadata]
Extract the following information from the header blocks only:
- Title: The main title of the document.
- Authors: A list of author names (if multiple). If no authors, set to null.
- Institution/Source: The organization, affiliation, or source of the document (e.g., university, journal, news agency). If missing, set to null.
- Publication Info: Venue, date, conference, journal, etc. If missing, set to null.

**Note:** Do not extract the abstract (Abstract/Summary) – it belongs to the main content!

[Task 2: Mark redundant block indices (deduplication)]
Some blocks may contain only metadata (title, authors, institution, copyright, publication info) and should be removed to avoid duplication. Identify blocks that consist **solely** of such metadata. Put their indices in the `redundant_indices` list.
**Crucial rules:**
- If a block contains any part of the main text (including the first sentence of the introduction, abstract, or body), it and all subsequent blocks MUST NOT be marked redundant.
- Once you encounter a block that clearly starts the main content (e.g., "Abstract", "Introduction", "1.", "第一章"), that block and all later blocks are excluded from `redundant_indices`.
- Blocks that mix metadata with a few words of main text (e.g., "Title: ... This paper studies ...") are NOT considered purely metadata and should not be marked redundant.

Output only the following JSON structure (fields may be null if not found):
{{
    "Title": "Document Title",
    "Authors": ["Author1", "Author2"] or null,
    "Institution_Source": "Institution or Source Name" or null,
    "Publication_Info": "Conference/Journal/Date" or null,
    "redundant_indices": [0, 1, 2]
}}

Document preamble text blocks (each block begins with [index]):
{blocks_text_for_llm}"""

    meta_response = call_vlm(meta_prompt)
    meta_response_clean = meta_response.replace("```json", "").replace("```", "").strip()

    redundant_indices = []
    try:
        meta_json = json.loads(meta_response_clean)
        redundant_indices = meta_json.get("redundant_indices", [])
        authors = meta_json.get('Authors', [])
        authors_str = ", ".join(authors) if isinstance(authors, list) else str(authors)
        global_meta_content = (
            f"[Page 1] The relevant information about this paper is as follows: "
            f"title: {meta_json.get('Title', 'Unknown')}. "
            f"authors: {authors_str}. "
            f"affiliations/institution/source: {meta_json.get('Institution_Source', 'Unknown')}. "
            f"publication Venue (publish): {meta_json.get('Publication_Info', 'Unknown')}."
        )
    except Exception as e:
        print(f"  [警告] 元数据 JSON 解析失败，降级处理: {e}")
        global_meta_content = f"[Page 1] [Document Global Metadata] 提取失败，请参考正文。"

    temp_chunks = []
    temp_chunks.append({
        "id": f"page_1_chunk_0",
        "type": "text",
        "page_number": 1,
        "caption": "Document Metadata",
        "content": global_meta_content,
        "modal_path": None
    })
    # ================= 阶段零结束 =================

    # ================= 阶段一：图表注预绑定 =================
    for i, item in enumerate(raw_list):
        itype = item.get("type", "")
        text_val = (item.get("text") or item.get("latex") or "").strip()
        if not text_val:
            continue

        is_cap = itype in ["caption", "figure_caption", "table_caption"]

        if not is_cap and itype == "text":
            if re.match(r'^(Figure|Fig\.|Table|图|表)\s*[\dA-Z]+[:\.：\s]', text_val, re.IGNORECASE):
                is_cap = True
            elif re.match(r'^\([a-z]\)\s*', text_val, re.IGNORECASE):
                for offset in [-2, -1, 1, 2]:
                    idx = i + offset
                    if 0 <= idx < len(raw_list) and raw_list[idx].get("type") in ["image", "table"]:
                        is_cap = True
                        break

        if is_cap and not item.get("_used_as_caption"):
            bound = False
            # 向前寻找图表
            idx = i - 1
            while idx >= 0:
                target = raw_list[idx]
                ttype = target.get("type", "")
                ttext = (target.get("text") or target.get("latex") or "").strip()
                if ttype in ["image", "table"]:
                    existing = target.get("_extracted_caption", "")
                    target["_extracted_caption"] = (existing + "\n" + text_val).strip()
                    bound = True
                elif ttype in ["caption", "figure_caption", "table_caption"] or target.get("_used_as_caption"):
                    pass
                elif ttype == "text" and (re.match(r'^(Figure|Fig\.|Table|图|表)\s', ttext, re.IGNORECASE) or re.match(r'^\([a-z]\)\s', ttext, re.IGNORECASE)):
                    pass
                else:
                    break
                idx -= 1

            # 向后寻找图表
            idx = i + 1
            while idx < len(raw_list):
                target = raw_list[idx]
                ttype = target.get("type", "")
                ttext = (target.get("text") or target.get("latex") or "").strip()
                if ttype in ["image", "table"]:
                    existing = target.get("_extracted_caption", "")
                    target["_extracted_caption"] = (existing + "\n" + text_val).strip()
                    bound = True
                elif ttype in ["caption", "figure_caption", "table_caption"] or target.get("_used_as_caption"):
                    pass
                elif ttype == "text" and (re.match(r'^(Figure|Fig\.|Table|图|表)\s', ttext, re.IGNORECASE) or re.match(r'^\([a-z]\)\s', ttext, re.IGNORECASE)):
                    pass
                else:
                    break
                idx += 1

            if bound:
                item["_used_as_caption"] = True

    # ================= 阶段二：结构化分块 =================
    chunk_id = 1
    text_buffer = []
    pending_modals = []
    current_len = 0
    in_references = False

    def flush_buffer(force=False):
        nonlocal chunk_id, text_buffer, pending_modals, current_len, in_references
        if in_references and not force:
            return
        if not text_buffer and not pending_modals:
            return

        if text_buffer:
            merged_text = ""
            page_num = text_buffer[0][3] if len(text_buffer[0]) > 3 else 1
            page_prefix = f"[Page {page_num}] "

            for t_type, t_level, t_content, _ in text_buffer:
                t_content = t_content.strip()
                if not t_content:
                    continue
                is_title = (t_type == 'title') or (t_level is not None)
                if is_title:
                    level = t_level if t_level else 2
                    prefix = "#" * min(level, 6)
                    merged_text += f"\n{prefix} {t_content}\n"
                elif t_type == 'equation':
                    if merged_text and not merged_text.endswith('\n') and not merged_text.endswith(' '):
                        merged_text += " "
                    clean_eq = t_content.strip('$\n ')
                    merged_text += f"${clean_eq}$"
                elif t_type == 'interline_equation':
                    clean_eq = t_content.strip('$\n ')
                    merged_text += f"\n$$\n{clean_eq}\n$$\n"
                elif t_type in ['list', 'item']:
                    merged_text += f"\n- {t_content.replace(chr(10), ' ')}"
                elif in_references:
                    merged_text += f"{t_content.replace(chr(10), ' ')}\n"
                else:
                    if merged_text and not merged_text.endswith('\n') and not merged_text.endswith(' '):
                        merged_text += " "
                    merged_text += t_content.replace("\n", " ")

            merged_text = clean_text(merged_text)
            if merged_text:
                temp_chunks.append({
                    "id": f"page_{page_num}_chunk_{chunk_id}",
                    "type": "text",
                    "page_number": page_num,
                    "caption": "",
                    "content": page_prefix + merged_text,
                    "modal_path": None
                })
                chunk_id += 1

        for modal in pending_modals:
            m_type = modal.get('type')
            extracted_cap = extract_captions_from_item(modal) or modal.get('_extracted_caption', '')
            m_path = modal.get('img_path')
            if m_type == 'table':
                m_content = modal.get('markdown') or modal.get('html') or modal.get('table_body') or modal.get('text') or ""
            elif m_type == 'image':
                m_content = m_path if m_path else ""
            else:
                m_content = ""

            m_page_num = modal.get('page_idx', 0) + 1
            if m_path:
                absolute_modal_path = os.path.abspath(os.path.join(image_base_dir, m_path))
            else:
                absolute_modal_path = None

            temp_chunks.append({
                "id": f"page_{m_page_num}_chunk_{chunk_id}",
                "type": m_type,
                "page_number": m_page_num,
                "caption": extracted_cap,
                "content": m_content,
                "modal_path": absolute_modal_path
            })
            chunk_id += 1

        text_buffer.clear()
        pending_modals.clear()
        current_len = 0

    for i, item in enumerate(raw_list):
        if item.get("_used_as_caption"):
            continue
        if i in redundant_indices:
            continue
        itype = item.get("type")
        current_page_idx = item.get("page_idx", 0) + 1

        if itype in ["text", "title", "list", "item", "equation", "interline_equation", "footnote"]:
            content = item.get("text") or item.get("latex") or ""
            if not content.strip():
                continue

            if not in_references and re.search(r'^(References|参考文献)\b', content.strip(), re.IGNORECASE):
                flush_buffer(force=True)
                in_references = True

            t_level = item.get("text_level")
            is_title = (itype == 'title') or (t_level is not None)

            if is_title:
                has_regular_text = any(not (t[0] == 'title' or t[1] is not None) for t in text_buffer)
                if has_regular_text:
                    flush_buffer(force=True)

            text_buffer.append((itype, t_level, content, current_page_idx))
            current_len += len(content)

            if not in_references and not is_title:
                force_flush = len(pending_modals) > 0 and is_sentence_end(content)
                if (is_sentence_end(content) and current_len >= MIN_CHUNK_CHARS) or force_flush:
                    flush_buffer()

        elif itype in ["image", "table"]:
            if text_buffer and is_sentence_end(text_buffer[-1][2]):
                flush_buffer(force=True)
            pending_modals.append(item)
            if not text_buffer:
                flush_buffer(force=True)

    flush_buffer(force=True)

    # ================= 阶段三：VLM 描述生成 =================
    print(f"  提取完成，共 {len(temp_chunks)} 个初步块，开始调用 VLM 生成多模态描述...")
    for i, ch in enumerate(temp_chunks):
        if ch["type"] in ["image", "table"]:
            prev_txt = get_nearest_context(temp_chunks, i, "prev")[-800:]
            next_txt = get_nearest_context(temp_chunks, i, "next")[:800]
            context_str = f"【前文】：\n{prev_txt}\n\n【后文】：\n{next_txt}"
            orig_caption = ch["caption"]
            page_num = ch.get("page_number", 1)
            page_prefix = f"[Page {page_num}] "

            print(f"    -> 正在处理 {ch['type']} (ID: {ch['id']})...")

            full_img_path = None
            if ch.get("modal_path"):
                full_img_path = ch["modal_path"]  # 已经是绝对路径
            img_b64 = encode_image(full_img_path)

            if ch["type"] == "image":
                prompt = (
                    "You are a top-tier expert in multimodal document parsing and entity extraction. Please describe the content of this image in detail and structurally based on the following information. Your ultimate goal is to provide high-density retrieval keywords and a comprehensive description to empower a Retrieval-Augmented Generation (RAG) system.\n\n"
                    "【Context Information】(Paper paragraphs before and after the image, for reference)\n"
                    f"{context_str}\n\n"
                    "【Original Caption】\n"
                    f"{orig_caption}\n\n"
                    "【Task Requirements】\n"
                    "1. Combine the image itself and context to explain the core method, data results, or model structure shown in the figure.\n"
                    "2. Describe key visual elements in the image, such as: axis meanings, legend content, data trends, comparison groups, highlighted markers, etc.\n"
                    "3. If the image is a flowchart or architecture diagram, explain the function of each module and the information flow.\n"
                    "4. If the image is a data chart (line chart, bar chart, etc.), summarize the main findings or conclusions.\n"
                    "5. If the original caption contains comprehensive descriptions of multiple sub-figures (e.g., a, b), focus on combining the current input image content to accurately describe the part directly related to this image.\n"
                    "6. If the image has a caption, you must fully include the original caption content and naturally integrate it into the description, especially preserving the numbering in the caption (such as Figure 1, Figure 3, etc.) for subsequent citation.\n"
                    "7. Core Retrieval Entities (CRITICAL): To maximize RAG retrieval accuracy, exhaustively extract all proper nouns and technical terms from the image (especially from the legend, axes, and module labels). This includes baseline models, dataset names, evaluation metrics, and specific framework components.\n"
                    "8. Output Format: First, provide a coherent descriptive paragraph (up to 1000 words). Then, start a new line with exactly 'Keywords: ' followed by a comma-separated list of the extracted entities from requirement 7."
                )
                ai_desc = call_vlm(prompt, image_base64=img_b64)

            elif ch["type"] == "table":
                safe_table = str(ch["content"])[:2500]
                prompt = (
                    "You are a top-tier expert in tabular data analysis and entity extraction. Please analyze the content of this table in detail and structurally based on the following information. Your ultimate goal is to provide high-density retrieval keywords and a precise summary to empower a Retrieval-Augmented Generation (RAG) system.\n\n"
                    "【Context Information】\n"
                    f"{context_str}\n\n"
                    "【Table Text Content】\n"
                    f"{safe_table}\n\n"
                    "【Original Caption】\n"
                    f"{orig_caption}\n\n"
                    "【Task Requirements】\n"
                    "1. If a table image is provided, please analyze it combining the table structure and text content.\n"
                    "2. First briefly explain the theme of the table (e.g., performance comparison of different models on XX task).\n"
                    "3. Identify key comparison dimensions in the table (rows, columns), and point out the most prominent results (such as highest score, best model).\n"
                    "4. Summarize the main conclusions conveyed by the table, such as: which method is optimal, how variables affect performance, data patterns, etc.\n"
                    "5. If the table contains multiple sub-tasks or datasets, point out the highlights of each part separately.\n"
                    "6. If the table has a caption, you must fully include the original caption content and naturally integrate it into the description, especially preserving the numbering in the caption (such as Table 1, Table 3, etc.) for subsequent citation.\n"
                    "7. Core Retrieval Entities (CRITICAL): To ensure high retrieval hit rates, exhaustively extract all specific entities from the table headers and first columns. You MUST extract and list: all compared models/baselines, all dataset/task names, and all evaluation metrics (e.g., Accuracy, F1).\n"
                    "8. Output Format: First, provide a coherent descriptive paragraph (up to 1000 words). Then, start a new line with exactly 'Keywords: ' followed by a comma-separated list of the extracted entities from requirement 7."
                )
                ai_desc = call_vlm(prompt, image_base64=img_b64)
            else:
                ai_desc = ""

            ch["content"] = page_prefix + ai_desc

    # ================= 写入最终文件 =================
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(temp_chunks, f, ensure_ascii=False, indent=4)

    print(f"  完成：{output_json_path} (共 {len(temp_chunks)} 个块)")

def find_content_list(paper_dir):
    """
    在论文目录下查找 content_list.json 文件。
    返回 (文件路径, 文件所在目录)
    """
    auto_dir = os.path.join(paper_dir, "auto")
    if os.path.isdir(auto_dir):
        for file in os.listdir(auto_dir):
            if file.endswith("_content_list.json") or file == "content_list.json":
                return os.path.join(auto_dir, file), auto_dir
    for file in os.listdir(paper_dir):
        if file.endswith("_content_list.json") or file == "content_list.json":
            return os.path.join(paper_dir, file), paper_dir
    matches = glob.glob(os.path.join(paper_dir, "**", "*content_list*.json"), recursive=True)
    if matches:
        path = matches[0]
        return path, os.path.dirname(path)
    return None, None

def find_images_dir(paper_dir, content_dir):
    """
    根据论文根目录和 content_list 所在目录，确定图片文件夹路径。
    """
    candidates = [
        os.path.join(content_dir, "images"),
        os.path.join(paper_dir, "images"),
        os.path.join(paper_dir, "auto", "images"),
        os.path.join(content_dir, "img"),
        os.path.join(paper_dir, "img"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    return None

def get_processed_papers(output_root):
    """读取已处理的论文名集合"""
    record_file = os.path.join(output_root, "processed.txt")
    if os.path.exists(record_file):
        with open(record_file, 'r') as f:
            return set(line.strip() for line in f if line.strip())
    return set()

def mark_paper_processed(output_root, paper_name):
    """将论文名记录到已处理文件"""
    os.makedirs(output_root, exist_ok=True)
    record_file = os.path.join(output_root, "processed.txt")
    with open(record_file, 'a') as f:
        f.write(paper_name + "\n")

def process_all_papers(input_root, output_root):
    """
    增量处理 input_root 下的所有子目录：
    - 仅处理未在 processed.txt 中记录的论文
    - 按名称升序处理
    - 处理成功后记录到 processed.txt，失败的不记录（下次可重试）
    """
    if not os.path.isdir(input_root):
        print(f"错误：输入路径 {input_root} 不是有效目录")
        return

    processed = get_processed_papers(output_root)
    all_items = os.listdir(input_root)
    paper_dirs = [d for d in all_items if os.path.isdir(os.path.join(input_root, d))]
    to_process = [d for d in paper_dirs if d not in processed]
    to_process.sort()

    if not to_process:
        print("没有新的论文需要处理。")
        return

    print(f"发现 {len(to_process)} 篇新论文，按顺序处理：")
    for paper_name in to_process:
        print(f"\n========== 处理新论文：{paper_name} ==========")
        paper_dir = os.path.join(input_root, paper_name)
        # time.sleep(10)

        content_list_path, content_dir = find_content_list(paper_dir)
        if content_list_path is None:
            print(f"跳过 {paper_name}：未找到 content_list.json 文件")
            continue

        images_dir = find_images_dir(paper_dir, content_dir)
        if images_dir is None:
            print(f"警告：{paper_name} 未找到图片目录，将不会附加图片到 VLM 描述中")
            images_dir = ""
        else:
            # ✅ 关键修改：如果路径以/images 结尾，去掉它
            if images_dir.endswith("/images") or images_dir.endswith("\\images"):
                images_dir = os.path.dirname(images_dir)
                print(f"  -> 修正图片目录：{images_dir}")

        output_json_path = os.path.join(output_root, paper_name, "chunks.json")

        try:
            # "modal_path": "/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/output/1601.02166/auto/images/images/b6ab7e71f7ec8d1189124211f1e19ca7da50908643d7af07331ed0b173e95939.jpg"
            # 这里images_dir的路径会多一个/images，怎么去掉？

            transform_to_optimal_chunks(content_list_path, output_json_path, images_dir)
            mark_paper_processed(output_root, paper_name)
        except Exception as e:
            print(f"!!! 处理 {paper_name} 时发生异常：{e}")
            import traceback
            traceback.print_exc()
            continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量处理论文，生成逻辑块并调用VLM生成描述")
    parser.add_argument("--input_dir", default="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/output1",
                        help="包含多个论文子目录的输入根目录")
    parser.add_argument("--output_dir", default="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/chunk_output1",
                        help="输出根目录，每个论文的结果将保存在其子目录下的 chunk.json")
    args = parser.parse_args()

    process_all_papers(args.input_dir, args.output_dir)
    print("\n🎉 所有新论文处理完毕！")