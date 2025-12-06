import pandas as pd
import os
import logging
import sys
import re
from dotenv import load_dotenv
from openai import OpenAI

# --- 配置区 ---
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

# 1. 路径设置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments_output")
load_dotenv(os.path.join(PROJECT_ROOT, '.env'))

# 2. 输入文件 (请修改为您实际生成的 CSV 文件名)
CSV_FILENAME = "results_100_qasper_dev_图聚类_k15_step5_size100_semantic_0.8.csv"
INPUT_CSV = os.path.join(RESULTS_DIR, CSV_FILENAME)
OUTPUT_CSV = os.path.join(RESULTS_DIR, CSV_FILENAME.replace(".csv", "_llm_scored.csv"))

# 3. 模型配置 (使用现有的 DeepSeek 配置)
API_KEY = os.environ.get("SILICONFLOW_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
BASE_URL = "https://api.siliconflow.cn/v1"  # 硅基流动地址
MODEL_NAME = "deepseek-ai/DeepSeek-V3"      # 模型名称


if not API_KEY:
    logging.error("未找到 API Key，请检查 .env 文件或环境变量。")
    sys.exit(1)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def get_llm_score(question, gold_answer, model_prediction):
    """
    调用 DeepSeek 对单个问答进行评分 (1-5分)
    """
    # 针对 Qasper 特性的评分 Prompt
    # 强调：Gold Answer 可能是抽取式的短语，而 Prediction 是生成式的长句。
    prompt = f"""
You are an expert academic evaluator. Your task is to rate the quality of an AI assistant's answer to a question about a research paper, comparing it against the ground truth.

Question: "{question}"

Ground Truth (Gold Reference): "{gold_answer}"
(Note: The ground truth is often a short list of keywords or extracted spans.)

AI Model Prediction: "{model_prediction}"

Evaluation Criteria:
- **Score 5 (Perfect)**: The prediction correctly includes all key information from the ground truth. It may be more verbose or complete sentences, which is acceptable.
- **Score 4 (Good)**: The prediction captures the main correct answer but might miss a minor detail or contain slight irrelevance.
- **Score 3 (Fair)**: The prediction captures some part of the truth but misses significant information or hallucinates.
- **Score 2 (Poor)**: The prediction is mostly incorrect or irrelevant.
- **Score 1 (Bad)**: The prediction is completely wrong, factually contradictory, or says "I don't know" when the answer exists.

**IMPORTANT**: Do not penalize the AI for being more verbose than the ground truth, as long as the core answer matches.

Output format:
Just output the single number (1, 2, 3, 4, or 5). No explanation is needed.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful and fair judge."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0, # 降低随机性
            max_tokens=10    # 我们只需要一个数字
        )
        content = response.choices[0].message.content.strip()
        
        # 尝试提取数字
        match = re.search(r'\b([1-5])\b', content)
        if match:
            return int(match.group(1))
        else:
            logging.warning(f"无法解析评分结果: {content}")
            return None
            
    except Exception as e:
        logging.error(f"评分 API 调用失败: {e}")
        return None

def main():
    if not os.path.exists(INPUT_CSV):
        logging.error(f"找不到输入文件: {INPUT_CSV}")
        return

    logging.info(f"正在读取文件: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)

    # 检查必要列
    if 'gold_answer' not in df.columns or 'model_prediction' not in df.columns:
        logging.error("CSV 文件缺少 'gold_answer' 或 'model_prediction' 列。")
        return

    logging.info(f"开始评分，共 {len(df)} 条数据...")
    
    scores = []
    for idx, row in df.iterrows():
        # 处理空数据
        q = str(row['question'])
        g = str(row['gold_answer'])
        p = str(row['model_prediction'])
        
        score = get_llm_score(q, g, p)
        scores.append(score)
        
        # 每5条打印一次进度
        if (idx + 1) % 5 == 0:
            logging.info(f"已处理 {idx + 1}/{len(df)}...")

    df['llm_score'] = scores
    
    # 计算统计信息
    valid_scores = [s for s in scores if s is not None]
    if valid_scores:
        avg_score = sum(valid_scores) / len(valid_scores)
        logging.info("\n" + "="*40)
        logging.info(f" LLM 评分完成 (Model: {MODEL_NAME})")
        logging.info("="*40)
        logging.info(f" 平均分: {avg_score:.2f} / 5.0")
        logging.info("="*40 + "\n")
    else:
        logging.warning("未能生成任何有效分数。")

    # 保存结果
    try:
        df.to_csv(OUTPUT_CSV, index=False)
        logging.info(f"带分数的详细结果已保存至: {OUTPUT_CSV}")
    except Exception as e:
        logging.error(f"保存文件失败: {e}")

if __name__ == "__main__":
    main()