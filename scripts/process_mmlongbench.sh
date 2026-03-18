#!/bin/bash

# ===================== 配置项（根据你的需求修改） =====================
# INPUT_DIR="./pdfs"          # 待处理的PDF文件夹（所有PDF放在这里）
# OUTPUT_ROOT="./mineru_output"  # 批量输出的根目录

# INPUT_DIR="/home/ljy/task/MyLinear/LinearRAG-main/dataset/MMLongBench-Doc/data/documents"         # data/documents待处理PDF目录
# OUTPUT_ROOT="/home/ljy/task/MyLinear/LinearRAG-main/dataset/MMLongBench-Doc/output"  # 输出根目录
# MINERU_BACKEND="pipeline"   # MinerU后端（和你单文件命令一致）
# PARSE_METHOD="auto"         # 解析方式（默认auto即可）
# LOG_FILE="./batch_mineru.log"  # 批量处理日志文件
export CUDA_VISIBLE_DEVICES=6

INPUT_DIR="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/documents"         # data/documents待处理PDF目录
OUTPUT_ROOT="/home/ljy/task/MyLinear/LinearRAG-main/dataset/qasper/output"  # 输出根目录
MINERU_BACKEND="pipeline"   # MinerU后端（和你单文件命令一致）
PARSE_METHOD="auto"         # 解析方式（默认auto即可）
LOG_FILE="./batch_mineru.log"  # 批量处理日志文件
# ===================== 初始化 =====================
# 创建输出根目录和日志文件
mkdir -p "${INPUT_DIR}" "${OUTPUT_ROOT}"
touch "${LOG_FILE}"

# 初始化统计变量
success_count=0
fail_count=0
total_count=0

# ===================== 批量处理逻辑 =====================
echo "===== 开始批量处理PDF（$(date)） =====" | tee -a "${LOG_FILE}"
echo "输入目录: ${INPUT_DIR}" | tee -a "${LOG_FILE}"
echo "输出根目录: ${OUTPUT_ROOT}" | tee -a "${LOG_FILE}"
echo "======================================" | tee -a "${LOG_FILE}"

# 遍历INPUT_DIR下的所有PDF文件（支持递归：把*换成**/*.pdf）
for pdf_file in "${INPUT_DIR}"/*.pdf; do
    # 跳过非文件（比如空目录）
    [ -f "${pdf_file}" ] || continue
    
    # 统计总数
    total_count=$((total_count + 1))
    
    # 获取PDF文件名（不含路径、不含后缀）
    pdf_filename=$(basename "${pdf_file}" .pdf)
    # 为每个PDF创建独立输出目录
    # output_dir="${OUTPUT_ROOT}/${pdf_filename}"
    # mkdir -p "${output_dir}"

    echo -e "\n[${total_count}] 开始处理: ${pdf_file}" | tee -a "${LOG_FILE}"
    echo "输出目录: ${OUTPUT_ROOT}" | tee -a "${LOG_FILE}"

    # 执行MinerU命令（和你单文件的命令格式一致）
    mineru -p "${pdf_file}" -o "${OUTPUT_ROOT}" -b "${MINERU_BACKEND}" --method "${PARSE_METHOD}"
    
    # 检查命令执行结果
    if [ $? -eq 0 ]; then
        echo "[成功] 处理完成: ${pdf_file}" | tee -a "${LOG_FILE}"
        success_count=$((success_count + 1))
    else
        echo "[失败] 处理出错: ${pdf_file}" | tee -a "${LOG_FILE}"
        fail_count=$((fail_count + 1))
    fi
done

# ===================== 输出汇总 =====================
echo -e "\n===== 批量处理完成（$(date)） =====" | tee -a "${LOG_FILE}"
echo "总计PDF数: ${total_count}" | tee -a "${LOG_FILE}"
echo "成功数: ${success_count}" | tee -a "${LOG_FILE}"
echo "失败数: ${fail_count}" | tee -a "${LOG_FILE}"
echo "日志文件: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "输出目录: ${OUTPUT_ROOT}" | tee -a "${LOG_FILE}"