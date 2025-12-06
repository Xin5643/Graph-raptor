import os
import logging
import json
import csv
import pickle
import sys
from dotenv import load_dotenv

# --- 1. 环境与路径配置 ---
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

load_dotenv(dotenv_path=os.path.join(PROJECT_ROOT, '.env'))

from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
# 引入 Embedding 模型
from raptor import DeepSeekQAModel, SiliconFlowEmbeddingModel 

# --- 2. 实验参数与文件路径 ---
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TREE_SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_trees")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments_output")

QA_FILE = os.path.join(DATA_DIR, "qasper_dev_qa_pairs.jsonl")

# 树文件名配置 (需与 build 阶段一致)
K_NEIGHBORS = 15
K_STEP = 5
MAX_CLUSTER_SIZE = 100
TREE_NAME = f"qasper_dev_图聚类_k15_step5_size100_semantic_0.8.pkl"
TREE_PATH = os.path.join(TREE_SAVE_DIR, TREE_NAME)

# 输出结果文件
RESULTS_FILE = os.path.join(RESULTS_DIR, f"results_100_{TREE_NAME.replace('.pkl', '.csv')}")

# ==================== 测试数量控制 ====================
TEST_SAMPLE_LIMIT = 100 
# ====================================================

# --- 3. 自定义学术问答模型 ---
class QasperScientificQAModel(DeepSeekQAModel):
    def __init__(self, model="deepseek-ai/DeepSeek-V3"): 
        super().__init__(model=model)

    def _get_prompt(self, context, question):
        return f"""
You are a rigorous scientific research assistant. Your task is to answer questions about a research paper based ONLY on the provided context fragments.

Context:
{context}

Question:
{question}

Instructions:
1. Synthesize the information from the provided context to answer the question accurately.
2. If the context contains conflicting information, explicitly mention the conflict.
3. If the answer cannot be deduced from the provided context, you MUST state "I cannot answer this based on the provided context." Do not fabricate information.
4. Keep the answer technical, concise, and professional.

Answer:
"""

def evaluate_tree():
    logging.info("--- 开始 Qasper 数据集评估阶段 ---")
    
    # 1. 检查文件
    if not os.path.exists(TREE_PATH):
        logging.error(f"树文件未找到: {TREE_PATH}")
        return
    if not os.path.exists(QA_FILE):
        logging.error(f"QA 文件未找到: {QA_FILE}")
        return

    # 2. 加载 RAPTOR 树
    logging.info(f"正在加载 RAPTOR 树: {TREE_PATH} ...")
    try:
        with open(TREE_PATH, "rb") as f:
            tree = pickle.load(f)
        logging.info("树加载成功。")
    except Exception as e:
        logging.error(f"加载树文件失败: {e}")
        return

    # 3. 初始化 Agent
    try:
        # A. 初始化 QA 模型
        custom_qa_model = QasperScientificQAModel()
        
        # B. 初始化 Embedding 模型 (必须步骤！检索需要它)
        # 使用与构建阶段相同的模型，确保向量空间一致
        embedding_model = SiliconFlowEmbeddingModel(model="BAAI/bge-m3")

        # C. 创建配置，传入 QA 模型 和 Embedding 模型
        config = RetrievalAugmentationConfig(
            qa_model=custom_qa_model,
            embedding_model=embedding_model # <--- 关键修复：添加此参数
        )
        
        raptor_agent = RetrievalAugmentation(config=config, tree=tree)
        logging.info("RAPTOR Agent 初始化完成。")
    except Exception as e:
        logging.error(f"初始化 RAPTOR Agent 失败: {e}")
        return

    # 4. 加载 QA 数据
    all_questions = []
    try:
        with open(QA_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    all_questions.append(json.loads(line))
        logging.info(f"QA文件加载完成，共包含 {len(all_questions)} 个问题。")
    except Exception as e:
        logging.error(f"读取 QA 文件失败: {e}")
        return

    # ==================== 应用数量限制 ====================
    if TEST_SAMPLE_LIMIT is not None and isinstance(TEST_SAMPLE_LIMIT, int):
        if TEST_SAMPLE_LIMIT > len(all_questions):
            questions_to_test = all_questions
        else:
            questions_to_test = all_questions[:TEST_SAMPLE_LIMIT]
            logging.info(f"配置已启用限制：仅测试前 {TEST_SAMPLE_LIMIT} 个问题。")
    else:
        questions_to_test = all_questions
        logging.info("配置未启用限制：将测试所有问题。")
    # ====================================================

    results = []
    logging.info(f"开始对 {len(questions_to_test)} 个问题进行回答生成...")

    for i, item in enumerate(questions_to_test):
        question_text = item['question']
        gold_answer = item['label']
        article_title = item.get('article_title', 'Unknown')
        paper_id = item.get('article_id', 'Unknown')
        
        logging.info(f"[{i + 1}/{len(questions_to_test)}] Processing ID: {item['id']}")

        try:
            response, layer_info = raptor_agent.answer_question(
                question=question_text,
                top_k=10,
                collapse_tree=True,
                return_layer_information=True
            )
            
            results.append({
                "id": item['id'],
                "paper_id": paper_id,
                "article_title": article_title,
                "question": question_text,
                "gold_answer": gold_answer,
                "model_prediction": response,
                "layers_used": str(layer_info)
            })
            
        except Exception as e:
            logging.warning(f"回答问题 ID {item['id']} 时出错: {e}")
            continue

    if results:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        keys = results[0].keys()
        try:
            with open(RESULTS_FILE, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(results)
            logging.info(f"评估完成！结果已保存至: {RESULTS_FILE}")
        except Exception as e:
            logging.error(f"保存 CSV 结果失败: {e}")
    else:
        logging.warning("没有生成任何结果。")

if __name__ == "__main__":
    if "DEEPSEEK_API_KEY" not in os.environ:
        logging.warning("警告: 未检测到 DEEPSEEK_API_KEY，QA 可能会失败。")
    if "SILICONFLOW_API_KEY" not in os.environ:
        logging.warning("警告: 未检测到 SILICONFLOW_API_KEY，Embedding 可能会失败。")
        
    evaluate_tree()