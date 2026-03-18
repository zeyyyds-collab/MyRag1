import json
import os
import re
import base64
from openai import OpenAI
import argparse

# ================= ⚙️ 配置区域 =================

INPUT_CONTENT_LIST = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/2311.16502v3_content_list.json"
OUTPUT_JSON = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/chunks.json"
IMAGE_BASE_DIR = "/home/ljy/task/MyLinear/LinearRAG-main/dataset/dataset/output/2311.16502v3/auto/" 

MIN_CHUNK_CHARS = 800  

VLM_BASE_URL = "http://localhost:8008/v1"
VLM_MODEL_NAME = "local-model" 
VLM_API_KEY = "EMPTY"

client = OpenAI(api_key=VLM_API_KEY, base_url=VLM_BASE_URL)

# ==========================================
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\n{3,}', '\n', text)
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
    text = text.strip()
    if not text: return False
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

    # ================= 阶段一：图表注预绑定与锚点扩散 =================
    for item in raw_list:
        if item.get("type") in ["image", "table"]:
            item["_extracted_caption"] = extract_captions_from_item(item)

    for i, item in enumerate(raw_list):
        itype = item.get("type", "")
        text_val = (item.get("text") or item.get("latex") or "").strip()
        if not text_val: continue
        
        is_main_cap = False
        is_sub_cap = False
        
        if itype in ["caption", "figure_caption", "table_caption"]:
            is_main_cap = True
        elif itype == "text":
            if re.match(r'^(Figure|Fig\.|Table|图|表)\s*[\dA-Z]+[:\.：\s]', text_val, re.IGNORECASE):
                is_main_cap = True
            elif re.match(r'^\([a-z]\)\s*', text_val, re.IGNORECASE):
                is_sub_cap = True

        if (is_main_cap or is_sub_cap) and not item.get("_used_as_caption"):
            bound = False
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

    for i, item in enumerate(raw_list):
        if item.get("type") in ["image", "table"]:
            m_type = item.get("type")
            cap = item.get("_extracted_caption", "").strip()
            
            if m_type == "image":
                anchor_pattern = r'^(Figure|Fig\.|图)\s*[\dA-Z]+[:\.：\s]'
            else:
                anchor_pattern = r'^(Table|表)\s*[\dA-Z]+[:\.：\s]'
                
            if not re.match(anchor_pattern, cap, re.IGNORECASE):
                found_anchor = ""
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
                            
                        if re.match(anchor_pattern, t_cap, re.IGNORECASE):
                            found_anchor = t_cap
                            break
                
                if found_anchor:
                    if cap and cap not in found_anchor:
                        item["_extracted_caption"] = found_anchor + "\n" + cap
                    else:
                        item["_extracted_caption"] = found_anchor

    # ================= 阶段二：建树与正文缓冲区 =================
    doc_tree_root = {
        "node_id": "ROOT",
        "title": meta_json.get("Title", "Document_Root"),
        "metadata": meta_json, 
        "level": 0,
        "start_page": 1,
        "end_page": 1,
        "children": [],
        "leaf_ids": [f"page_1_chunk_0"] 
    }
    active_stack = [doc_tree_root]

    chunk_id = 1
    text_buffer = []       
    pending_modals = []    
    current_len = 0
    in_references = False  

    def flush_buffer(force=False):
        nonlocal chunk_id, text_buffer, pending_modals, current_len, in_references, active_stack
        
        if in_references and not force: return
        if not text_buffer and not pending_modals: return
            
        if text_buffer:
            merged_text = ""
            page_num = text_buffer[0][3] if len(text_buffer[0]) > 3 else 1
            page_prefix = f"[Page {page_num}] "
            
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
                    # 【核心：Markdown 降维渲染】将被剥夺身份的子标题渲染为 ### 
                    prefix = ""
                    if t_level is not None:
                        prefix = "\n\n" + "#" * min(6, int(t_level)) + " "
                        
                    if merged_text and not merged_text.endswith('\n') and not merged_text.endswith(' '):
                        merged_text += " "
                    
                    if prefix:
                        merged_text += prefix + t_content.replace("\n", " ").strip() + "\n\n"
                    else:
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


    # ================= 遍历解析列表的主循环 (核心安检区) =================
    for i, item in enumerate(raw_list):
        if item.get("_used_as_caption"): continue
        if i in redundant_indices: continue

        itype = item.get("type", "")
        current_page_idx = item.get("page_idx", 0) + 1
        t_level = item.get("text_level")
        
        content = item.get("text") or item.get("latex") or ""
        clean_text_for_title = re.sub(r'^(#{1,6})\s*', '', content).strip()
        
        # 用于特征检测，消除换行干扰
        clean_text_single_line = re.sub(r'\s*\n\s*', ' ', clean_text_for_title)
        
        # 修复附录缺空格
        clean_text_single_line = re.sub(r'^(\d+(?:\.\d+)*)\.?([A-Za-z\u4e00-\u9fa5])', r'\1 \2', clean_text_single_line)
        clean_text_single_line = re.sub(r'^([A-Z]+(?:\.\d+)+)\.?([A-Za-z\u4e00-\u9fa5])', r'\1 \2', clean_text_single_line)

        is_real_title = False
        level = 1
        
        # 1. 学术标题强特征提取
        num_match = re.match(r'^(\d+(?:\.\d+)*)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', clean_text_single_line)
        app_match = re.match(r'^([A-Z]+(?:\.\d+)+)\.?(?:\s+|(?=[A-Za-z\u4e00-\u9fa5]))', clean_text_single_line)
        chapter_match = re.match(r'^([A-Z]|I{1,3}|IV|V|VI{1,3}|IX|X)\.\s+[A-Za-z]', clean_text_single_line)
        appendix_match = re.match(r'^(Appendix|附录)\s+[A-Z0-9]', clean_text_single_line, re.IGNORECASE)
        academic_match = re.match(r'^(Abstract|Introduction|Background|Method(ology)?|Experiments?|Results?|Discussion|Conclusion(s)?|References|Related Work|Acknowledgments?|Ethics Statement|Reproducibility Statement|Broader Impact|摘要|引言|结论|参考文献)\b', clean_text_single_line, re.IGNORECASE)

        has_strong_prefix = bool(num_match or app_match or chapter_match or appendix_match)

        # ========================================================
        # 2. 黑名单一票否决 (核心纠错区：加入了对冒号、分号的极限绞杀)
        # ========================================================
        is_fake = False
        
        # 绝对黑名单：无论有没有标号，只要命中立刻击毙
        if clean_text_for_title.count('\n') > 1:
            is_fake = True 
        elif re.search(r'\.{3,}|\s+[1-9]\d*$', clean_text_single_line):
            is_fake = True 
        elif "http://" in clean_text_single_line or "https://" in clean_text_single_line:
            is_fake = True
            
        # 弱黑名单：针对非明确学术前缀的文本
        if not is_fake and not has_strong_prefix:
            if len(clean_text_single_line) > 100 or len(clean_text_single_line) < 3:
                is_fake = True
            # 【核心修复】：加入了冒号 : 和分号 ; 防止计算步骤变成大章
            elif re.search(r'[.!?。！？:：;；]$', clean_text_single_line):
                is_fake = True
            elif re.match(r'^(Option|Ground Truth|Error Category|Error Reason|Question|Answer|Explanation|GPT-4V|Discipline|Subject|Subfield|Topic|Category|Rationale|Hint|Skill|List of|Table of)s?[:\s]', clean_text_single_line, re.IGNORECASE):
                is_fake = True
            elif re.match(r'^(\([A-E]\)|[A-E]\.)\s+', clean_text_single_line):
                is_fake = True
            elif clean_text_single_line.startswith('•') or clean_text_single_line.startswith('-'):
                is_fake = True
                
        # 针对带标号文本的补刀：即便是 "1. xxx:" 这种带数字标号的，只要以冒号结尾，也杀无赦！
        if has_strong_prefix and re.search(r'[.!?。！？:：;；]$', clean_text_single_line):
            is_fake = True

        # 3. 确立真实标题资格 (彻底抛弃对 MinerU itype == 'title' 的信任)
        if not is_fake and content.strip():
            if num_match:
                is_real_title = True
                parts = [p for p in num_match.group(1).split('.') if p]
                level = len(parts)
            elif app_match:
                is_real_title = True
                parts = [p for p in app_match.group(1).split('.') if p]
                level = len(parts)
            elif chapter_match or academic_match or appendix_match:
                is_real_title = True
                level = 1

        # ================= 标题建树核心 =================
        if is_real_title:
            final_clean_title = clean_text_single_line
            
            # 长标题防污染截断 (解决 MinerU 把附录标题和正文连在一起的问题)
            if len(final_clean_title) > 80:
                match = re.search(r'^(.{10,80}?)([:.?!])\s', final_clean_title)
                if match:
                    final_clean_title = match.group(1) + match.group(2)
                else:
                    final_clean_title = final_clean_title[:80] + "..."

            # 大标题碎片拦截
            paper_title = meta_json.get('Title', '')
            if paper_title:
                title_words = set(re.findall(r'[a-z0-9]+', final_clean_title.lower()))
                paper_words = set(re.findall(r'[a-z0-9]+', paper_title.lower()))
                if title_words and len(title_words.intersection(paper_words)) / len(title_words) >= 0.8 and len(final_clean_title) > 10:
                    continue 

            flush_buffer(force=True)
            
            while len(active_stack) > 1 and active_stack[-1]["level"] >= level:
                active_stack.pop()
                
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
                    
            continue 

        # ================= 降维打击与 Markdown 合并区 =================
        # 只要没有被判定为真实树节点的，统统流放至此作为正文合并！
        if itype in ["text", "list", "item", "equation", "interline_equation", "footnote", "title"]:
            if not content.strip(): continue
            
            if not in_references and re.search(r'^(References|参考文献)\b', content.strip(), re.IGNORECASE):
                flush_buffer(force=True) 
                in_references = True
                
            safe_type = "text" if itype == "title" else itype
            safe_level = t_level
            
            # 洗白伪标题格式
            if is_fake or not is_real_title:
                if is_fake:
                    # 对于 Option:, multimodal interpretation. 等等，彻底剥夺层级，变为纯句子
                    safe_level = None 
                elif itype == 'title' or t_level is not None:
                    # 对于 "Art: Visual Arts" 这类合理但不该建树的分类头，保留层级并在后续转化为 Markdown ### 
                    try:
                        safe_level = max(3, int(t_level)) if t_level is not None else 3
                    except:
                        safe_level = 3
                else:
                    safe_level = None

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
    
    # ================= 阶段三：VLM 生成 =================
    print(f"提取完成，共有 {len(temp_chunks)} 个初步 Chunk，开始调用大模型生成多模态描述...")
    
    for i, ch in enumerate(temp_chunks):
        if ch["type"] in ["image", "table"]:
            prev_txt = get_nearest_context(temp_chunks, i, "prev")[-800:]
            next_txt = get_nearest_context(temp_chunks, i, "next")[:800]
            
            context_str = f"【前文】：\n{prev_txt}\n\n【后文】：\n{next_txt}"
            orig_caption = ch["caption"] 
            
            page_num = ch.get("page_number", 1)
            page_prefix = f"[Page {page_num}] "
            
            print(f"  -> 正在处理 {ch['type']} (ID: {ch['id']})...")
            
            full_img_path = os.path.join(IMAGE_BASE_DIR, ch["modal_path"]) if ch.get("modal_path") else None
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
                    "8. Output Format: First, provide a coherent descriptive paragraph (up to 500 words). Then, start a new line with exactly 'Keywords: ' followed by a comma-separated list of the extracted entities from requirement 7."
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
                    "8. Output Format: First, provide a coherent descriptive paragraph (up to 500 words). Then, start a new line with exactly 'Keywords: ' followed by a comma-separated list of the extracted entities from requirement 7."
                )
                ai_desc = call_vlm(prompt, image_base64=img_b64)
            ch["content"] = page_prefix + ai_desc 

    # ================= 写入最终文件 =================
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(temp_chunks, f, ensure_ascii=False, indent=4)
    
    tree_output_path = os.path.join(os.path.dirname(output_path), "doc_tree.json")
    with open(tree_output_path, 'w', encoding='utf-8') as f:
        json.dump(doc_tree_root, f, ensure_ascii=False, indent=4)
    print(f"\n🎉 处理完毕！共生成 {len(temp_chunks)} 个高优逻辑块，VLM 描述已全部就绪。")
    print(f"输出文件路径：{os.path.abspath(output_path)}")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    transform_to_optimal_chunks(INPUT_CONTENT_LIST, OUTPUT_JSON)