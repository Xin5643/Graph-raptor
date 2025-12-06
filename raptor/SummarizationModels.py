import logging
import os
from abc import ABC, abstractmethod
from typing import Tuple, Dict
from openai import OpenAI, APIStatusError
from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class BaseSummarizationModel(ABC):
    @abstractmethod
    def summarize(self, context, max_tokens=150):
        pass


class GPT3TurboSummarizationModel(BaseSummarizationModel):
    def __init__(self, model="gpt-3.5-turbo"):

        self.model = model

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def summarize(self, context, max_tokens=500, stop_sequence=None):

        try:
            client = OpenAI()

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": f"Write a summary of the following, including as many key details as possible: {context}:",
                    },
                ],
                max_tokens=max_tokens,
            )

            return response.choices[0].message.content

        except Exception as e:
            print(e)
            return e


class GPT3SummarizationModel(BaseSummarizationModel):
    def __init__(self, model="text-davinci-003"):

        self.model = model

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def summarize(self, context, max_tokens=500, stop_sequence=None):

        try:
            client = OpenAI()

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": f"Write a summary of the following, including as many key details as possible: {context}:",
                    },
                ],
                max_tokens=max_tokens,
            )

            return response.choices[0].message.content

        except Exception as e:
            print(e)
            return e


def is_retryable_error(exception):
    """
    判断一个异常是否是可重试的。
    这包括：
    - APIStatusError 且状态码为 429 (Too Many Requests), 500 (Internal Server Error),
      502 (Bad Gateway), 503 (Service Unavailable), 504 (Gateway Timeout)。
    """
    return (
        isinstance(exception, APIStatusError) and
        exception.status_code in [429, 500, 502, 503, 504]
    )
# --- 结束 ---

class DeepSeekSummarizationModel(BaseSummarizationModel):
    def __init__(self, model="deepseek-ai/DeepSeek-V3", api_key=None, base_url="https://api.siliconflow.cn/v1"):
        """
        初始化 DeepSeek 摘要模型。

        Args:
            model (str): DeepSeek 模型名称 (例如 "deepseek-chat").
            api_key (str, optional): 你的 DeepSeek API 密钥。默认为 os.environ.get("DEEPSEEK_API_KEY").
            base_url (str): DeepSeek API 的基础 URL。
        """
        self.model = model
        self.api_key = api_key or os.environ.get("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise ValueError("未找到 DeepSeek API 密钥。请设置 SILICONFLOW_API_KEY 环境变量或将其传递给构造函数。")
        self.base_url = base_url

        self.client = OpenAI(
            api_key=self.api_key, 
            base_url=self.base_url,
            max_retries=0 
        )

        logging.info(f"已初始化 DeepSeekSummarizationModel，模型: {self.model}")


    @retry(
        # wait: 采用指数退避策略。最小等待30秒，最大等待240秒（4分钟）。
        
        wait=wait_random_exponential(min=60, max=240),
        # stop: 最多尝试10次。
        stop=stop_after_attempt(25),
        # retry: 只有在 is_retryable_error 函数返回 True 时才进行重试。
        retry=retry_if_exception(is_retryable_error)
    )
    def _attempt_summarize(self, context, max_tokens):
        """内部方法，包含重试逻辑的摘要尝试。"""
        
        system_prompt = """You are a professional text summarization engine. Your task is to generate a concise and accurate summary of the text provided by the user. Please strictly adhere to the following rules:
1. Directly output the summary content without adding any preamble, explanation, or irrelevant pleasantries, such as “This is the summary:” or “The summary is as follows:”.
2. The abstract must be in English, regardless of the language of the original text.
3. The abstract should be highly condensed, containing only the core information and key points of the original text."""

        user_prompt = f"Please summarize the following text:\n\n---\nSTART OF TEXT\n---\n\n{context}\n\n---\nEND OF TEXT\n---"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
                stream=False
            )
            if response.choices and response.choices[0].message and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            else:
                logging.error("DeepSeek API 响应格式不符合预期。")
                # 响应格式不正确不应该重试，直接抛出 ValueError
                raise ValueError("DeepSeek API 响应格式不符合预期。")
        # 精确捕获 API 状态错误，用于触发重试
        except APIStatusError as e:
            logging.warning(f"DeepSeek API 调用遇到可重试错误 (Status: {e.status_code})，即将重试... 错误: {e.message}")
            raise  # 重新抛出异常以触发 tenacity 的重试机制
        # 捕获其他所有意料之外的错误，这些错误不应该被重试
        except Exception as e:
            logging.error(f"DeepSeek API 调用失败，发生非预期错误: {e}")
            raise # 重新抛出，让上层调用知道发生了严重问题
        # --- 结束 ---

    def summarize(self, context, max_tokens=250):
        """
        使用 DeepSeek 模型为给定的上下文生成摘要。

        Args:
            context (str): 要摘要的文本。
            max_tokens (int): 摘要的近似最大 token 数。

        Returns:
            str: 生成的摘要。
        """
        try:
            return self._attempt_summarize(context, max_tokens)
        except Exception as e:
            # 多次重试后记录最终错误
            logging.error(f"多次重试后未能从 DeepSeek 获取摘要: {e}")
            return f"错误: 无法从 DeepSeek 检索摘要。 {e}"



