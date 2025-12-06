import os
import logging
import sys
from dotenv import load_dotenv

# --- 1. 环境与路径配置 ---
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (假设脚本在 scripts/ 或根目录下，向上回溯以确保找到 raptor 包)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# 加载 .env 文件
load_dotenv(dotenv_path=os.path.join(PROJECT_ROOT, '.env'))

# 引入 RAPTOR 模块
try:
    from raptor import (
        RetrievalAugmentation,
        RetrievalAugmentationConfig,
        DeepSeekQAModel,
        DeepSeekSummarizationModel,
        SiliconFlowEmbeddingModel
    )
except ImportError as e:
    logging.error(f"无法导入 RAPTOR 模块，请检查 sys.path 设置。当前 PROJECT_ROOT: {PROJECT_ROOT}")
    raise e

# --- 2. 实验参数配置 ---
# 数据文件路径 (与 preprocess_qasper.py 输出一致)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CORPUS_FILE = os.path.join(DATA_DIR, "qasper_dev_corpus.txt")
TREE_SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_trees")

# ==================== 核心实验参数 (与 build_tujulei_tree.py 保持一致) ====================
# 1. 聚类参数
K_NEIGHBORS = 15       # 初始 k 值
K_STEP = 5             # k 值随层级增加的步长
MAX_CLUSTER_SIZE = 100 # 强制最大聚类规模

# 2. 叶节点构建参数
MAX_TOKENS = 100       # 叶节点最大 token 数 (学术论文建议较小以保持精度)
USE_SEMANTIC_SPLIT = False # 控制变量：使用固定 Token 分块，专注于验证图聚类效果
# =======================================================================================

# 动态生成树的保存名称，包含关键参数以便区分实验
TREE_NAME = f"qasper_dev_图聚类_k{K_NEIGHBORS}_step{K_STEP}_size{MAX_CLUSTER_SIZE}_tokenbased.pkl"
TREE_SAVE_PATH = os.path.join(TREE_SAVE_DIR, TREE_NAME)


def build_tree():
    logging.info(f"--- 开始构建 Qasper 数据集 RAPTOR 树 ---")
    logging.info(f"语料库路径: {CORPUS_FILE}")
    logging.info(f"实验参数: k={K_NEIGHBORS}, step={K_STEP}, max_size={MAX_CLUSTER_SIZE}")

    # 1. 检查语料库
    if not os.path.exists(CORPUS_FILE):
        logging.error(f"错误: 语料库文件未找到: {CORPUS_FILE}")
        logging.error("请先运行 preprocess_qasper.py 生成语料库。")
        return

    try:
        with open(CORPUS_FILE, 'r', encoding='utf-8') as f:
            corpus_text = f.read()
        logging.info(f"语料库加载完成，总字符数: {len(corpus_text)}")
        if len(corpus_text) == 0:
            logging.error("语料库为空，无法构建树。")
            return
    except Exception as e:
        logging.error(f"读取语料库时出错: {e}")
        return

    # 2. 初始化模型与配置
    try:
        logging.info("正在初始化模型 (DeepSeek QA/Summary, SiliconFlow Embedding)...")
        qa_model = DeepSeekQAModel()
        summarization_model = DeepSeekSummarizationModel()
        # 使用 BAAI/bge-m3，支持多语言和长文本，适合学术论文
        embedding_model = SiliconFlowEmbeddingModel(model="BAAI/bge-m3")

        # --- 核心：注入图聚类参数 ---
        clustering_parameters = {
            "method": "leiden",
            "k": K_NEIGHBORS,
            "k_step": K_STEP,
            "max_cluster_size": MAX_CLUSTER_SIZE,
            "resolution_base": 1.0,
            "resolution_step": 0.2,
            "resolution_increase_on_split": 0.5
        }

        raptor_config = RetrievalAugmentationConfig(
            qa_model=qa_model,
            summarization_model=summarization_model,
            embedding_model=embedding_model,
            tb_max_tokens=MAX_TOKENS,
            # 将聚类参数字典传入配置
            tb_clustering_params=clustering_parameters
        )
        
        logging.info("RAPTOR 配置已构建。")

    except Exception as e:
        logging.error(f"模型初始化失败，请检查 API Key 和网络连接: {e}")
        return

    # 3. 构建树
    try:
        raptor_agent = RetrievalAugmentation(config=raptor_config)
        
        logging.info("开始添加文档并构建树 (这可能需要一段时间)...")
        # 注意：这里使用 use_multithreading=True 加速嵌入
        raptor_agent.add_documents(
            corpus_text,
            use_multithreading=True,
            use_semantic_splitting=USE_SEMANTIC_SPLIT
        )
        logging.info("树构建完成。")

    except Exception as e:
        logging.error(f"构建树过程中出错: {e}", exc_info=True)
        return

    # 4. 保存树
    try:
        os.makedirs(TREE_SAVE_DIR, exist_ok=True)
        raptor_agent.save(TREE_SAVE_PATH)
        logging.info(f"成功！树文件已保存至: {TREE_SAVE_PATH}")
        logging.info(f"文件名: {TREE_NAME}")
    except Exception as e:
        logging.error(f"保存树文件时出错: {e}")

if __name__ == "__main__":
    # 简单的环境变量检查
    if "SILICONFLOW_API_KEY" not in os.environ:
        logging.warning("警告: 未检测到 SILICONFLOW_API_KEY，Embedding 可能会失败。")
    if "DEEPSEEK_API_KEY" not in os.environ:
        logging.warning("警告: 未检测到 DEEPSEEK_API_KEY，摘要可能会失败。")
        
    build_tree()