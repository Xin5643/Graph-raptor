import os
import logging
import json
from datasets import load_dataset

# --- 配置区 ---
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

CORPUS_OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, "qasper_dev_corpus.txt")
QA_PAIRS_OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, "qasper_dev_qa_pairs.jsonl")


DEBUG_PRINTED = False

def format_paper_text(paper_data):
    """格式化论文文本"""
    title = paper_data.get('title', 'Untitled')
    abstract = paper_data.get('abstract', '')
    full_text = paper_data.get('full_text', {})
    
    text_parts = []
    text_parts.append(f"Title: {title}")
    if abstract:
        text_parts.append(f"Abstract: {abstract}")
    
    # 鲁棒处理 full_text
    if isinstance(full_text, dict):
        # HF Dataset 格式
        section_names = full_text.get('section_name', [])
        paragraphs_list = full_text.get('paragraphs', [])
        if isinstance(section_names, list) and isinstance(paragraphs_list, list):
            for sec_name, paras in zip(section_names, paragraphs_list):
                if sec_name: text_parts.append(f"\nSection: {sec_name}")
                for p in paras:
                    if p: text_parts.append(str(p))
    elif isinstance(full_text, list):
        # List 格式
        for section in full_text:
            if isinstance(section, dict):
                sec_name = section.get('section_name', '')
                if sec_name: text_parts.append(f"\nSection: {sec_name}")
                paras = section.get('paragraphs', [])
                for p in paras:
                    if p: text_parts.append(str(p))
                    
    return title, "\n\n".join(text_parts)

def recursive_find_answer(data):
    """
    暴力递归搜索：在任意嵌套结构中寻找答案键。
    """
    if isinstance(data, dict):
        # 1. 检查是否存在答案键
        if 'free_form_answer' in data:
            val = data['free_form_answer']
            if val and isinstance(val, str) and val.strip():
                return val.strip()
        
        if 'extractive_spans' in data:
            val = data['extractive_spans']
            if val and isinstance(val, list) and val:
                # 过滤有效span
                valid_spans = [s for s in val if s and isinstance(s, str) and s.strip()]
                if valid_spans:
                    return "; ".join(valid_spans)
        
        # 2. 如果没找到，递归遍历所有 Values
        for v in data.values():
            res = recursive_find_answer(v)
            if res: return res
            
    elif isinstance(data, list):
        # 3. 如果是列表，递归遍历所有元素
        for item in data:
            res = recursive_find_answer(item)
            if res: return res
            
    return None

def get_best_answer(answers_list):
    """
    包装函数，包含调试打印
    """
    global DEBUG_PRINTED
    

    if not DEBUG_PRINTED and answers_list:
        logging.info(f"\n{'='*20} [结构透视] 第一条答案数据的原始结构 {'='*20}")
        logging.info(json.dumps(answers_list, default=str, indent=2, ensure_ascii=False))
        logging.info(f"{'='*60}\n")
        DEBUG_PRINTED = True
        
    # 使用递归搜索
    return recursive_find_answer(answers_list)

def process_qasper_dataset():
    logging.info("正在加载 Qasper 数据集...")
    try:
        dataset = load_dataset("allenai/qasper", split="validation")
        logging.info(f"数据集加载成功，样本数: {len(dataset)}")
    except Exception as e:
        logging.error(f"加载数据集失败: {e}")
        return

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    all_paper_texts = []
    qa_pairs = []
    
    logging.info("开始处理数据...")
    
    for idx, paper in enumerate(dataset):
        try:
            # 确保 paper 是字典
            if not isinstance(paper, dict):
                continue

            paper_id = paper.get('id', str(idx))
            title, formatted_text = format_paper_text(paper)
            
            all_paper_texts.append(formatted_text)
            
            # 处理 QAS
            qas = paper.get('qas', {})
            iterator = []
            
            # 标准化提取 iterator
            if isinstance(qas, dict):
                qs = qas.get('question', [])
                ans = qas.get('answers', [])
                # 确保是列表且长度匹配
                if isinstance(qs, list) and isinstance(ans, list) and len(qs) == len(ans):
                    iterator = zip(qs, ans)
                else:
                    logging.warning(f"论文 {idx} 的 question/answers 结构异常或长度不匹配")
            
            elif isinstance(qas, list):
                for q_obj in qas:
                    if isinstance(q_obj, dict):
                        iterator.append((q_obj.get('question'), q_obj.get('answers')))

            # 遍历问题
            for q_text, ans_data in iterator:
                if not q_text: continue
                
                # 无论 ans_data 是列表还是字典，recursive_find_answer 都能处理
                gold_answer = get_best_answer(ans_data)
                
                if gold_answer:
                    qa_pairs.append({
                        "id": f"{paper_id}_{len(qa_pairs)}",
                        "article_id": paper_id,
                        "article_title": title,
                        "question": q_text,
                        "label": gold_answer,
                        "dataset": "qasper"
                    })

        except Exception as e:
            if idx < 3: logging.warning(f"处理第 {idx} 行时出错: {e}")
            continue

    if not all_paper_texts:
        logging.error("没有生成任何有效数据。")
        return

    # 保存文件
    with open(CORPUS_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n\n\n--- NEW PAPER START ---\n\n\n".join(all_paper_texts))
    logging.info(f"Qasper 语料库已保存至: {CORPUS_OUTPUT_FILE}")

    with open(QA_PAIRS_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in qa_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    count = len(qa_pairs)
    if count > 0:
        logging.info(f"成功！QA 对已保存至: {QA_PAIRS_OUTPUT_FILE} (共 {count} 个有效问答)")
    else:
        logging.error("依然是 0 个问答。请检查上方日志中的 [结构透视] 部分，查看答案数据的真实Key值。")

if __name__ == "__main__":
    process_qasper_dataset()