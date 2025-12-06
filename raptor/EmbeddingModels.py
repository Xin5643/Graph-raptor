import logging
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional # <--- 引入 Optional

import requests
import numpy as np
import os
import time
import tiktoken
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception_type
)

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class BaseEmbeddingModel(ABC):
    @abstractmethod
    def create_embedding(self, text: str) -> Optional[List[float]]: # <--- 修改1：返回值是单个嵌入或None
        """为单个文本创建嵌入。"""
        pass

    @abstractmethod
    def create_embeddings(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        """为文本列表批量创建嵌入，并返回 (embeddings_list, total_token_count)"""
        pass
    
    def get_embedding_dim(self) -> Optional[int]:
        """返回嵌入模型的维度。如果未知，则返回None。"""
        # 这是一个可选的方法，但对下游代码很有帮助
        return None


class OpenAIEmbeddingModel(BaseEmbeddingModel):
    def __init__(self, model="text-embedding-ada-002"):
        self.client = OpenAI()
        self.model = model

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            text = text.replace("\n", " ")
            return self.client.embeddings.create(input=[text], model=self.model).data[0].embedding
        except Exception:
            return None
    
    def create_embeddings(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        # 需要实现批量版本
        raise NotImplementedError


class SBertEmbeddingModel(BaseEmbeddingModel):

    def __init__(self, model_name="sentence-transformers/multi-qa-mpnet-base-cos-v1"):
        self.model = SentenceTransformer(model_name)

    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            return self.model.encode(text).tolist() # 确保返回的是list
        except Exception:
            return None

    def create_embeddings(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        # 需要实现批量版本
        raise NotImplementedError
    
    def get_embedding_dim(self) -> Optional[int]:
        return self.model.get_sentence_embedding_dimension()


class SiliconFlowEmbeddingModel(BaseEmbeddingModel):
    def __init__(self,
                 model="BAAI/bge-m3",
                 api_key=None,
                 base_url="https://api.siliconflow.cn/v1/embeddings"):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY")

        if not self.api_key:
            raise ValueError("未找到 SiliconFlow API 密钥。")

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        # 添加一个tokenizer用于估算token数，以防API不返回
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None
            logging.warning("tiktoken cl100k_base not found. Token count estimation may be inaccurate.")
            
        logging.info(f"SiliconFlowEmbeddingModel: 已初始化，模型: {self.model}")

    @retry(
        wait=wait_random_exponential(min=5, max=60),
        stop=stop_after_attempt(8),
        retry=retry_if_exception_type((
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.HTTPError
        ))
    )
    def _make_api_request(self, json_payload):
        response = requests.post(self.base_url, headers=self.headers, json=json_payload, timeout=60)
        
        if response.status_code == 429:
            logging.warning(f"收到 HTTP 429 Too Many Requests. Tenacity将根据策略等待后重试。")
        
        response.raise_for_status()
        return response.json()

    def create_embedding(self, text: str) -> Optional[List[float]]:
        """为单个文本创建嵌入，只返回嵌入向量或None。"""
        if not text or text.isspace():
            return None

        payload = {"model": self.model, "input": text}
        try:
            response_data = self._make_api_request(payload)
            # 只返回嵌入向量
            return response_data["data"][0]["embedding"]
        except (requests.exceptions.RequestException, ValueError, KeyError, IndexError) as e:
            # 捕获更多可能的错误，比如返回的data为空列表
            logging.error(f"SiliconFlow API (单个) 调用失败: {e}")
            return None # 失败时返回 None
    # ========================================================================

    def create_embeddings(self, texts: List[str], batch_size: int = 64) -> Tuple[List[List[float]], int]:
        """为文本列表批量创建嵌入，处理 API 限制，并返回嵌入列表和总token数。"""
        if not texts: return [], 0

        all_embeddings: List[Optional[List[float]]] = [None] * len(texts) # 初始化一个占位列表
        total_tokens_consumed = 0
        num_texts = len(texts)
        num_batches_total = (num_texts + batch_size - 1) // batch_size
        INTER_BATCH_DELAY_SECONDS = 0.5

        for i in range(num_batches_total):
            start_index = i * batch_size
            end_index = min((i + 1) * batch_size, num_texts)
            batch_texts = texts[start_index:end_index]

            if not batch_texts: continue

            payload = {"model": self.model, "input": batch_texts}
            logging.info(f"Embedding Batches: Processing batch {i+1}/{num_batches_total} (texts {start_index+1}-{end_index})")

            try:
                result = self._make_api_request(payload)
                
                batch_embeddings = [item["embedding"] for item in result["data"]]
                
                # 将结果放回正确的位置，即使API返回顺序不保证（虽然通常会保证）
                indices_in_batch = [item["index"] for item in result["data"]]
                for idx_in_batch, emb in zip(indices_in_batch, batch_embeddings):
                    original_index = start_index + idx_in_batch
                    all_embeddings[original_index] = emb

                batch_tokens = result.get("usage", {}).get("total_tokens")
                if batch_tokens is None and self.tokenizer:
                    batch_tokens = sum(len(self.tokenizer.encode(text)) for text in batch_texts)
                total_tokens_consumed += batch_tokens or 0

                if i < num_batches_total - 1:
                    time.sleep(INTER_BATCH_DELAY_SECONDS)

            except (requests.exceptions.RequestException, ValueError, KeyError, IndexError) as e:
                logging.error(f"SiliconFlow API (批量) 调用在批次 {i+1} 失败: {e}. 这个批次的嵌入将为空。")
                # 即使失败，也继续处理下一个批次，让已失败的批次保持为None

        # 过滤掉所有失败的嵌入（值为None）
        final_embeddings = [emb for emb in all_embeddings if emb is not None]

        if len(final_embeddings) != len(all_embeddings):
             logging.warning(f"有 {len(all_embeddings) - len(final_embeddings)} 个文本未能成功生成嵌入。")

        return final_embeddings, total_tokens_consumed
    


    def create_embeddings_batch(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """
        为文本列表批量创建嵌入，处理 API 批量大小限制，并在批次间加入延时。
        """
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
             raise TypeError("Input 'texts' must be a list of strings.")
        if not texts:
            return []

        all_embeddings: List[List[float]] = []
        num_texts = len(texts)
        num_batches_total = (num_texts + batch_size - 1) // batch_size

        
        INTER_BATCH_DELAY_SECONDS = 0.5 # 可调参数

        for i in range(num_batches_total):
            start_index = i * batch_size
            end_index = min((i + 1) * batch_size, num_texts)
            batch_texts = texts[start_index:end_index]

            if not batch_texts:
                continue

            payload = {"model": self.model, "input": batch_texts, "encoding_format": "float"}

            logging.info(f"Embedding Batches: Processing batch {i+1}/{num_batches_total} (texts {start_index+1}-{end_index} of {num_texts})")

            try:
                # 所有API调用都通过 _make_api_request，它内置了重试逻辑
                result = self._make_api_request(payload)

                if "data" in result and isinstance(result["data"], list) and len(result["data"]) == len(batch_texts):
                     current_batch_embeddings = [item.get("embedding") for item in result["data"]]
                     if all(emb is not None and isinstance(emb, list) for emb in current_batch_embeddings):
                          all_embeddings.extend(current_batch_embeddings)
                     else:
                          invalid_items_indices = [idx for idx, emb_item in enumerate(current_batch_embeddings) if not (emb_item is not None and isinstance(emb_item, list))]
                          logging.error(f"在API响应的批次 {i+1} 中发现无效的嵌入数据。无效索引（批内）: {invalid_items_indices}。部分响应数据: {result['data'][:5]}")
                          raise ValueError(f"API响应中包含无效的嵌入数据（批次 {i+1}）。")
                else:
                    logging.error(f"API响应格式或数量不匹配（批次 {i+1}）。预期 {len(batch_texts)} 个嵌入, 收到响应: {result}")
                    raise ValueError(f"API响应格式或数量不匹配（批次 {i+1}）。")

                # 在每个批次成功后，并且如果不是最后一个批次，则加入延时
                if i < num_batches_total - 1:
                    # logging.debug(f"批次 {i+1} 处理成功。等待 {INTER_BATCH_DELAY_SECONDS} 秒后处理下一个批次...")
                    time.sleep(INTER_BATCH_DELAY_SECONDS)

            except requests.exceptions.HTTPError as http_err:
                logging.error(f"批次 {i+1} 在多次重试后仍然发生 HTTPError: {http_err}", exc_info=True)
                # 决定是终止整个过程还是尝试跳过这个批次（后者会使最终嵌入列表与输入不一致）
                # 通常应该终止
                raise RuntimeError(f"SiliconFlow API call failed after retries for batch {i+1}: {http_err}") from http_err
            except Exception as e: # 包括 ValueError 等
                logging.error(f"处理嵌入批次 {i+1} 时发生错误: {e}", exc_info=True)
                raise RuntimeError(f"Error processing embedding batch {i+1}: {e}") from e


        if len(all_embeddings) != num_texts:
            # 这个错误通常表明在循环或结果合并中存在逻辑问题
            logging.critical(f"最终嵌入数量与输入文本数量严重不匹配！预期: {num_texts}, 得到: {len(all_embeddings)}。这不应该发生。")
            raise RuntimeError("内部错误：最终嵌入数量与输入文本数量不匹配。请检查批处理和结果合并逻辑。")

        return all_embeddings