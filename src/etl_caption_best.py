import json
import os
import re
import base64
from openai import OpenAI
import argparse

# ================= ⚙️ 配置区域 =================


# INPUT_CONTENT_LIST = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/linearRag/auto/linearRag_content_list.json"
# OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/linearRag/auto/chunks.json"
# IMAGE_BASE_DIR = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/linearRag/auto/" 

# INPUT_CONTENT_LIST = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/news/auto/news_content_list.json"
# OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/news/auto/chunks.json"
# IMAGE_BASE_DIR = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/news/auto/"


# INPUT_CONTENT_LIST = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/D19-1539/auto/D19-1539_content_list.json"
# OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/D19-1539/auto/chunks.json"
# IMAGE_BASE_DIR = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/D19-1539/auto/" 

INPUT_CONTENT_LIST = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/2311.16502v3_content_list.json"
OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/chunks.json"
IMAGE_BASE_DIR = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/" 

MIN_CHUNK_CHARS = 800  
# 注：已经去除了强制的 MAX_CHUNK_CHARS 切断机制，保证逻辑段落绝对完整

VLM_BASE_URL = "http://localhost:8008/v1"
VLM_MODEL_NAME = "local-model" 
VLM_API_KEY = "EMPTY"

client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_BASE_URL)
# ==========================================
def clean_text(text):
    """
    专门针对 PDF 解析文本的清洗函数：
    1. 压缩多余换行符
    2. 修复标点符号后的缺空格粘连问题 (如 "BERT.We" -> "BERT. We")
    """
    if not text:
        return ""
    
    # 1. 压缩多余的换行符：将 3 个及以上的换行统一替换为 2 个
    text = re.sub(r'\n{3,}', '\n', text)
    
    # # 2. 修复句号后缺空格粘连 (例如 "model.The", "BERT.We")
    # # 匹配规则：字母 + 句号 + 大写字母 -> 字母 + 句号 + 空格 + 大写字母
    # text = re.sub(r'([a-zA-Z])\.([A-Z])', r'\1. \2', text)
    
    # # 3. 修复逗号后缺空格粘连 (例如 "task,where")
    # text = re.sub(r'([a-zA-Z]),([a-zA-Z])', r'\1, \2', text)
    
    # # 4. 修复分号后缺空格粘连 (例如 "tasks;Second")
    # text = re.sub(r'([a-zA-Z]);([a-zA-Z])', r'\1; \2', text)
    
    # # 5. 修复括号前的缺空格 (例如 "model(BERT)")
    # text = re.sub(r'([a-zA-Z])(\()', r'\1 \2', text)
    
    # # 6. 修复 PDF 常见的标点错误（如果有连续的无意义空格则压缩）
    # text = re.sub(r' {2,}', ' ', text)
    
    return text.strip()

def encode_image(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def call_vlm(prompt, image_base64=None):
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
    """精确判断文本是否以句号、问号、叹号等完结"""
    text = text.strip()
    if not text: return False
    # 允许标点符号后跟着右括号或各种引号
    return bool(re.search(r'[.!?。！？][”"\'\)\]]*$', text))

def get_nearest_context(chunks, start_idx, direction="prev"):
    step = -1 if direction == "prev" else 1
    idx = start_idx + step
    while 0 <= idx < len(chunks):
        if chunks[idx]["type"] == "text":
            return chunks[idx]["content"]
        idx += step
    return "（无上下文信息）"

def transform_to_optimal_chunks(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"错误：未找到文件 {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        raw_list = json.load(f)

 # ================= 【新增】阶段零：构建全局元数据超级节点 (通用版) =================
    print("正在提取文档全局元数据 (Doc-Meta Node) 与去重打标...")
    
    # 收集前两页的文本块，带上它们在 raw_list 中的真实索引
    blocks_text_for_llm = ""
    for i, item in enumerate(raw_list):
        # 提取前两页的内容，涵盖报刊摘要较长或财报前言的情况
        if item.get("page_idx", 0) <= 1: 
            content = item.get("text") or item.get("latex") or ""
            itype = item.get("type", "")
            # 只把文本类和被丢弃的页眉页脚发给大模型判定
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
        
        # 格式化兼容不同类型文档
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

    # 初始化全局 chunks 列表
    temp_chunks = []
    
    # 强行将这个超级节点作为第 0 个 Chunk 插入
    temp_chunks.append({
        "id": f"page_1_chunk_0",
        "type": "text",
        "page_number": 1,
        "caption": "Document Metadata",
        "content": global_meta_content,
        "modal_path": None
    })
    # ================= 阶段零结束 =================
    # ================= 阶段一：图表注预绑定 (支持多子图) =================
    for item in raw_list:
        if item.get("type") in ["image", "table"]:
            item["_extracted_caption"] = extract_captions_from_item(item)

    # 【核心修复 2】：浮动文本标题的双向绑定（主标题置顶，子标题追加）
    for i, item in enumerate(raw_list):
        itype = item.get("type", "")
        text_val = (item.get("text") or item.get("latex") or "").strip()
        if not text_val: continue
        
        is_main_cap = False
        is_sub_cap = False
        
        if itype in ["caption", "figure_caption", "table_caption"]:
            is_main_cap = True
        elif itype == "text":
            # 探测主标题 (如 Figure 2:, Table 1.)
            if re.match(r'^(Figure|Fig\.|Table|图|表)\s*[\dA-Z]+[:\.：\s]', text_val, re.IGNORECASE):
                is_main_cap = True
            # 探测子图标题 (如 (a), (b))
            elif re.match(r'^\([a-z]\)\s*', text_val, re.IGNORECASE):
                is_sub_cap = True

        if (is_main_cap or is_sub_cap) and not item.get("_used_as_caption"):
            bound = False
            # 向前寻找
            idx = i - 1
            while idx >= 0:
                target = raw_list[idx]
                ttype = target.get("type", "")
                ttext = (target.get("text") or target.get("latex") or "").strip()
                
                if ttype in ["image", "table"]:
                    existing = target.get("_extracted_caption", "")
                    if text_val not in existing:
                        if is_main_cap:
                            target["_extracted_caption"] = (text_val + "\n" + existing).strip()
                        else:
                            target["_extracted_caption"] = (existing + "\n" + text_val).strip()
                    bound = True
                elif ttype in ["caption", "figure_caption", "table_caption"] or target.get("_used_as_caption"):
                    pass 
                elif ttype == "text" and (re.match(r'^(Figure|Fig\.|Table|图|表)\s', ttext, re.IGNORECASE) or re.match(r'^\([a-z]\)\s', ttext, re.IGNORECASE)):
                    pass 
                else:
                    break 
                idx -= 1

            # 向后寻找
            idx = i + 1
            while idx < len(raw_list):
                target = raw_list[idx]
                ttype = target.get("type", "")
                ttext = (target.get("text") or target.get("latex") or "").strip()
                
                if ttype in ["image", "table"]:
                    existing = target.get("_extracted_caption", "")
                    if text_val not in existing:
                        if is_main_cap:
                            target["_extracted_caption"] = (text_val + "\n" + existing).strip()
                        else:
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

    # 【核心修复 3】：图表锚点强制扩散 (Anchor Propagation)
    # 专门针对 MinerU 将主标题绑定在图(a)中，导致图(b)、(c)孤立并丢失主锚点的情况
    for i, item in enumerate(raw_list):
        if item.get("type") in ["image", "table"]:
            m_type = item.get("type")
            cap = item.get("_extracted_caption", "").strip()
            
            # 根据类型匹配前缀
            if m_type == "image":
                anchor_pattern = r'^(Figure|Fig\.|图)\s*[\dA-Z]+[:\.：\s]'
            else:
                anchor_pattern = r'^(Table|表)\s*[\dA-Z]+[:\.：\s]'
                
            # 如果当前图表缺少主锚点，则在邻居中寻找并共享
            if not re.match(anchor_pattern, cap, re.IGNORECASE):
                found_anchor = ""
                # 扫描范围扩大到前后 6 个区块，足以跨越大部分子图群
                search_offsets = [-1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6]
                for offset in search_offsets:
                    idx = i + offset
                    if 0 <= idx < len(raw_list):
                        target = raw_list[idx]
                        t_cap = ""
                        if target.get("type") in ["image", "table"]:
                            t_cap = target.get("_extracted_caption", "").strip()
                        elif target.get("type") in ["caption", "figure_caption", "table_caption", "text"] and not target.get("_used_as_caption"):
                            t_cap = (target.get("text") or target.get("latex") or "").strip()
                            
                        # 如果邻居身上有匹配的主锚点，借用过来！
                        if re.match(anchor_pattern, t_cap, re.IGNORECASE):
                            found_anchor = t_cap
                            break
                
                # 强行置顶插入主锚点
                if found_anchor:
                    if cap and cap not in found_anchor:
                        item["_extracted_caption"] = found_anchor + "\n" + cap
                    else:
                        item["_extracted_caption"] = found_anchor
    # ================= 阶段一结束 =================
        
    # ================= 【修复 3：元数据处理】 =================
    # 将提取出的 meta_json 直接作为属性保存在根节点，彻底解决元数据归属问题
    doc_tree_root = {
        "node_id": "ROOT",
        "title": meta_json.get("Title", "Document_Root"),
        "metadata": meta_json, 
        "level": 0,
        "start_page": 1,
        "end_page": 1,
        "children": [],
        "leaf_ids": [f"page_1_chunk_0"]  # 依然保留全局元数据 Chunk 供底层向量库检索
    }
    active_stack = [doc_tree_root]

    # ================= 阶段二：结构化分块与动态建树 =================
    chunk_id = 1
    text_buffer = []       
    pending_modals = []    
    current_len = 0
    in_references = False  


    def get_robust_level(text, original_level):
        """【终极修复：层级解析】精确识别数字及附录的混合多级标题"""
        text = text.strip()
        
        # 1. 匹配常规的数字标号 (e.g., "6.2", "6.2.1", 兼容缺空格 "6.2Structured")
        num_match = re.match(r'^(\d+(?:\.\d+)*)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', text)
        if num_match:
            parts = [p for p in num_match.group(1).split('.') if p]
            return len(parts) # "6"->1, "6.2"->2, "6.2.1"->3
            
        # 2. 【新增】：匹配附录字母+数字标号 (e.g., "E.1", "A.2.1", 兼容缺空格 "E.1Retrieval")
        # 规则：至少一个大写字母开头，跟着至少一个 ".数字"
        app_match = re.match(r'^([A-Z]+(?:\.\d+)+)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', text)
        if app_match:
            parts = [p for p in app_match.group(1).split('.') if p]
            return len(parts) # "E.1" -> 2, "A.2.1" -> 3
            
        # 3. Markdown 井号 (e.g., "### 6.2.1 NER")
        hash_match = re.match(r'^(#{1,6})\s+', text)
        if hash_match:
            return len(hash_match.group(1))
            
        # 4. 特定核心关键词默认归为一级标题
        if re.match(r'^(Abstract|Introduction|Conclusion|References|Related Work|Acknowledgments?|摘要|引言|结论|参考文献)\b', text, re.IGNORECASE):
            return 1
            
        # 5. 纯大写字母附录识别 (如 "Appendix A", "E ADDITIONAL EXPERIMENTS")
        if re.match(r'^(Appendix\s+[A-Z])\b', text, re.IGNORECASE):
            return 1

        # 6. 兜底：如果只是纯大写 "E ADDITIONAL..." 且上面都没命中，返回 1 (作为一级大章)
        return original_level if original_level else 1

    def flush_buffer(force=False):
        # ... (此处的 flush_buffer 保持上一版不变即可) ...
        nonlocal chunk_id, text_buffer, pending_modals, current_len, in_references, active_stack
        
        if in_references and not force: return
        if not text_buffer and not pending_modals: return
            
        if text_buffer:
            merged_text = ""
            page_num = text_buffer[0][3] if len(text_buffer[0]) > 3 else 1
            page_prefix = f"[Page {page_num}] "
            
            # 【完美融合上下文】：读取当前节点标题作为段落的强语境
            current_section_title = active_stack[-1]["title"]
            if current_section_title != "Document_Root" and current_section_title != meta_json.get("Title", ""):
                merged_text += f"[{current_section_title}]\n"

            for t_type, t_level, t_content, _ in text_buffer:
                t_content = t_content.strip()
                if not t_content: continue
                
                if t_type == 'equation': 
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
                new_chunk_id_str = f"page_{page_num}_chunk_{chunk_id}"
                temp_chunks.append({
                    "id": new_chunk_id_str,
                    "type": "text",
                    "page_number": page_num,
                    "caption": "",
                    "content": page_prefix + merged_text,
                    "modal_path": None
                })
                active_stack[-1]["leaf_ids"].append(new_chunk_id_str)
                chunk_id += 1
                
                # 每次生成文本 Chunk 后，根据其实际页码向上膨胀区间 
                for node in active_stack:
                    if page_num > node["end_page"]:
                        node["end_page"] = page_num
                
        for modal in pending_modals:
            m_type = modal.get('type')
            m_page_num = modal.get('page_idx', 0) + 1
            absolute_modal_path = os.path.abspath(os.path.join(IMAGE_BASE_DIR, modal.get('img_path'))) if modal.get('img_path') else None
            
            new_chunk_id_str = f"page_{m_page_num}_chunk_{chunk_id}"
            temp_chunks.append({
                "id": new_chunk_id_str, 
                "type": m_type,
                "page_number": m_page_num,                     
                
                # 【核心修复 4】：直接读取第一阶段完美构建好的 _extracted_caption，彻底抛弃 or 短路！
                "caption": modal.get('_extracted_caption', ''),      
                
                "content": modal.get('markdown') or modal.get('text') or "" if m_type == 'table' else (modal.get('img_path') or ""),          
                "modal_path": absolute_modal_path
            })
            active_stack[-1]["leaf_ids"].append(new_chunk_id_str)
            chunk_id += 1

            for node in active_stack:
                if m_page_num > node["end_page"]:
                    node["end_page"] = m_page_num
        text_buffer.clear()
        pending_modals.clear()
        current_len = 0


# ================= 遍历解析列表的主循环 =================
    for i, item in enumerate(raw_list):
        if item.get("_used_as_caption"): continue
        if i in redundant_indices: continue

        itype = item.get("type", "")
        current_page_idx = item.get("page_idx", 0) + 1
        t_level = item.get("text_level")
        
        # 1. 提取文本内容，并做基础清洗
        content = item.get("text") or item.get("latex") or ""
        clean_text_for_title = re.sub(r'^(#{1,6})\s*', '', content).strip()
        
        # 将换行符替换为空格，用于做黑名单安全检查 (防止 TOC 目录和长段落扰乱判断)
        clean_text_single_line = re.sub(r'\s*\n\s*', ' ', clean_text_for_title)
        
        # 修复附录缺空格 (如 A.1Engineering -> A.1 Engineering)
        clean_text_single_line = re.sub(r'^(\d+(?:\.\d+)*)\.?([A-Za-z\u4e00-\u9fa5])', r'\1 \2', clean_text_single_line)
        clean_text_single_line = re.sub(r'^([A-Z]+(?:\.\d+)+)\.?([A-Za-z\u4e00-\u9fa5])', r'\1 \2', clean_text_single_line)

        is_real_title = False
        level = 1
        
        # ========================================================
        # 【第一道防线：黑名单一票否决】 
        # 专门绞杀 PDF 解析时的排版错乱、伪标题、QA选项和目录项
        # ========================================================
        is_fake = False
        if len(clean_text_single_line) > 100 or len(clean_text_single_line) < 3:
            is_fake = True
        elif clean_text_for_title.count('\n') > 1: # 包含多个换行符的大概率是目录 TOC 或错乱段落
            is_fake = True
        elif re.search(r'[.!?。！？]$', clean_text_single_line): # 结尾是标点，说明这是一句完整的正文陈述
            is_fake = True
        elif re.search(r'\.{3,}|\s+[1-9]\d*$', clean_text_single_line): # 目录项 (TOC) 特征 (结尾是页码或包含省略号)
            is_fake = True
        elif re.match(r'^(Option|Ground Truth|Error Category|Error Reason|Question|Answer|Explanation|GPT-4V|Discipline|Subject|Subfield|Topic|Category|Rationale|Hint|Skill|List of|Table of)s?[:\s]', clean_text_single_line, re.IGNORECASE):
            is_fake = True # 核心：绝杀所有 QA 数据集的特征词
        elif re.match(r'^(\([A-E]\)|[A-E]\.)\s+', clean_text_single_line): # 选择题选项拦截 (如 "A. the ...", "(A) A new ...")
            is_fake = True
        elif "http://" in clean_text_single_line or "https://" in clean_text_single_line:
            is_fake = True # 绝杀链接和脚注
        elif clean_text_single_line.startswith('•') or clean_text_single_line.startswith('-'):
            is_fake = True

        # ========================================================
        # 【第二道防线：白名单绝对权威】
        # 不再盲目信任 MinerU 的 title 标签，只有符合学术标号的才能建树！
        # ========================================================
        if not is_fake and content.strip():
            num_match = re.match(r'^(\d+(?:\.\d+)*)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', clean_text_single_line)
            app_match = re.match(r'^([A-Z]+(?:\.\d+)+)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', clean_text_single_line)
            chapter_match = re.match(r'^([A-Z]|I{1,3}|IV|V|VI{1,3}|IX|X)\.\s+[A-Za-z]', clean_text_single_line)
            academic_match = re.match(r'^(Abstract|Introduction|Background|Method(ology)?|Experiments?|Results?|Discussion|Conclusion(s)?|References|Related Work|Acknowledgments?|Ethics Statement|Reproducibility Statement|Broader Impact|摘要|引言|结论|参考文献)\b', clean_text_single_line, re.IGNORECASE)
            
            if num_match:
                is_real_title = True
                parts = [p for p in num_match.group(1).split('.') if p]
                level = len(parts)
            elif app_match:
                is_real_title = True
                parts = [p for p in app_match.group(1).split('.') if p]
                level = len(parts)
            elif chapter_match or academic_match or re.match(r'^(Appendix|附录)\s+[A-Z0-9]', clean_text_single_line, re.IGNORECASE):
                is_real_title = True
                level = 1

        # ================= 标题建树核心逻辑 =================
        if is_real_title:
            final_clean_title = clean_text_single_line
            
            # 大标题碎片拦截 (防切碎的 Title)
            paper_title = meta_json.get('Title', '')
            if paper_title:
                title_words = set(re.findall(r'[a-z0-9]+', final_clean_title.lower()))
                paper_words = set(re.findall(r'[a-z0-9]+', paper_title.lower()))
                if title_words and len(title_words.intersection(paper_words)) / len(title_words) >= 0.8 and len(final_clean_title) > 10:
                    continue 

            flush_buffer(force=True)
            
            while len(active_stack) > 1 and active_stack[-1]["level"] >= level:
                active_stack.pop()
                
            # 安全的 Node ID 生成
            safe_node_id = re.sub(r'[^A-Za-z0-9_.]', '_', final_clean_title.replace(' ', '_'))
            safe_node_id = re.sub(r'_+', '_', safe_node_id).strip('_')[:40]

            new_node = {
                "node_id": f"SEC_{safe_node_id}", 
                "title": final_clean_title,
                "level": level,
                "start_page": current_page_idx,
                "end_page": current_page_idx,
                "children": [],
                "leaf_ids": []
            }
            active_stack[-1]["children"].append(new_node)
            active_stack.append(new_node)
        
            for node in active_stack:
                if current_page_idx > node["end_page"]:
                    node["end_page"] = current_page_idx
                    
            continue # 标题已被消费，直接进入下一次循环

        # ================= 下方处理真正的叶子内容 =================
        # 【降维打击】：只要没被白名单认定为真实树节点，管你是不是 title，统统打回正文！
        if itype in ["text", "list", "item", "equation", "interline_equation", "footnote", "title"]:
            if not content.strip(): continue
            
            if not in_references and re.search(r'^(References|参考文献)\b', content.strip(), re.IGNORECASE):
                flush_buffer(force=True) 
                in_references = True
                
            safe_type = "text" if itype == "title" else itype
            safe_level = t_level
            
            # 彻底洗白伪标题的格式，防止它们在 Markdown 里被渲染得过大
            if is_fake or not is_real_title:
                if is_fake:
                    # 命中黑名单的垃圾 (如 Option:)，彻底剥夺层级，变成跟正文连在一起的纯句子
                    safe_level = None 
                elif itype == 'title' and t_level is not None:
                    # 侥幸没进黑名单的分类头 (如 Art: Visual Arts)，降级为 h3 小节，保留结构供 LLM 理解
                    safe_level = max(3, t_level) 

            text_buffer.append((safe_type, safe_level, content, current_page_idx))
            current_len += len(content)
            
            if not in_references:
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

    # ================= 阶段三：双向上下文注入与 VLM 生成 =================
    print(f"提取完成，共有 {len(temp_chunks)} 个初步 Chunk，开始调用大模型生成多模态描述...")
    
    for i, ch in enumerate(temp_chunks):
        if ch["type"] in ["image", "table"]:
            prev_txt = get_nearest_context(temp_chunks, i, "prev")[-800:]
            next_txt = get_nearest_context(temp_chunks, i, "next")[:800]
            
            context_str = f"【前文】：\n{prev_txt}\n\n【后文】：\n{next_txt}"
            orig_caption = ch["caption"] 
            
            # 【新增：页码改造】为大模型提取到的图像文本增加页码前缀
            page_num = ch.get("page_number", 1)
            page_prefix = f"[Page {page_num}] "
            
            print(f"  -> 正在处理 {ch['type']} (ID: {ch['id']})...")
            
            full_img_path = os.path.join(IMAGE_BASE_DIR, ch["modal_path"]) if ch.get("modal_path") else None
            img_b64 = encode_image(full_img_path)

            if ch["type"] == "image":
                prompt = (
                    "You are an image analysis assistant. Please describe the content of this image in detail based on the following information.\n\n"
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
                    "7. The output should be a coherent paragraph (no more than 500 words), rich in information, objective and accurate, avoiding fabricating content not mentioned in the context."
                )
                ai_desc = call_vlm(prompt, image_base64=img_b64)
                
            elif ch["type"] == "table":
                safe_table = str(ch["content"])[:2500] 
                prompt = (
                    "You are a table analysis assistant. Please analyze the content of this table in detail based on the following information.\n\n"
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
                    "7. The output should be a coherent paragraph (no more than 500 words), with clear logic and highlighted key points."
                )
                ai_desc = call_vlm(prompt, image_base64=img_b64)
                
            # 【新增：页码改造3】把页码塞给 VLM 生成出来的最终描述开头
            ch["content"] = page_prefix + ai_desc 

    # ================= 写入最终文件 =================
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(temp_chunks, f, ensure_ascii=False, indent=4)
    

    # 【新增】：将提取出的树结构保存到本地
    tree_output_path = os.path.join(os.path.dirname(output_path), "doc_tree.json")
    with open(tree_output_path, 'w', encoding='utf-8') as f:
        json.dump(doc_tree_root, f, ensure_ascii=False, indent=4)
    print(f"\n🎉 处理完毕！共生成 {len(temp_chunks)} 个高优逻辑块，VLM 描述已全部就绪。")
    print(f"输出文件路径：{os.path.abspath(output_path)}")


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    transform_to_optimal_chunks(INPUT_CONTENT_LIST, OUTPUT_JSON)