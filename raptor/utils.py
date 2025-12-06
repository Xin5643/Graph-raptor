import logging
import re
from typing import Dict, List, Set, Callable, Optional 
import numpy as np
import tiktoken
from scipy import spatial

from .tree_structures import Node

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


def reverse_mapping(layer_to_nodes: Dict[int, List[Node]]) -> Dict[Node, int]:
    node_to_layer = {}
    for layer, nodes in layer_to_nodes.items():
        for node in nodes:
            node_to_layer[node.index] = layer
    return node_to_layer


def split_text(
    text: str, tokenizer: tiktoken.get_encoding("cl100k_base"), max_tokens: int, overlap: int = 0
):
    """
    Splits the input text into smaller chunks based on the tokenizer and maximum allowed tokens.
    
    Args:
        text (str): The text to be split.
        tokenizer (CustomTokenizer): The tokenizer to be used for splitting the text.
        max_tokens (int): The maximum allowed tokens.
        overlap (int, optional): The number of overlapping tokens between chunks. Defaults to 0.
    
    Returns:
        List[str]: A list of text chunks.
    """
    # Split the text into sentences using multiple delimiters
    delimiters = [".", "!", "?", "\n"]
    regex_pattern = "|".join(map(re.escape, delimiters))
    sentences = re.split(regex_pattern, text)
    
    # Calculate the number of tokens for each sentence
    n_tokens = [len(tokenizer.encode(" " + sentence)) for sentence in sentences]
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence, token_count in zip(sentences, n_tokens):
        # If the sentence is empty or consists only of whitespace, skip it
        if not sentence.strip():
            continue
        
        # If the sentence is too long, split it into smaller parts
        if token_count > max_tokens:
            sub_sentences = re.split(r"[,;:]", sentence)
            
            # there is no need to keep empty os only-spaced strings
            # since spaces will be inserted in the beginning of the full string
            # and in between the string in the sub_chuk list
            filtered_sub_sentences = [sub.strip() for sub in sub_sentences if sub.strip() != ""]
            sub_token_counts = [len(tokenizer.encode(" " + sub_sentence)) for sub_sentence in filtered_sub_sentences]
            
            sub_chunk = []
            sub_length = 0
            
            for sub_sentence, sub_token_count in zip(filtered_sub_sentences, sub_token_counts):
                if sub_length + sub_token_count > max_tokens:
                    
                    # if the phrase does not have sub_sentences, it would create an empty chunk
                    # this big phrase would be added anyways in the next chunk append
                    if sub_chunk:
                        chunks.append(" ".join(sub_chunk))
                        sub_chunk = sub_chunk[-overlap:] if overlap > 0 else []
                        sub_length = sum(sub_token_counts[max(0, len(sub_chunk) - overlap):len(sub_chunk)])
                
                sub_chunk.append(sub_sentence)
                sub_length += sub_token_count
            
            if sub_chunk:
                chunks.append(" ".join(sub_chunk))
        
        # If adding the sentence to the current chunk exceeds the max tokens, start a new chunk
        elif current_length + token_count > max_tokens:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap:] if overlap > 0 else []
            current_length = sum(n_tokens[max(0, len(current_chunk) - overlap):len(current_chunk)])
            current_chunk.append(sentence)
            current_length += token_count
        
        # Otherwise, add the sentence to the current chunk
        else:
            current_chunk.append(sentence)
            current_length += token_count
    
    # Add the last chunk if it's not empty
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def split_text_semantic(
    text: str,
    tokenizer: tiktoken.Encoding,
    max_tokens: int,
    embedding_function: Callable[[List[str]], List[List[float]]],
    semantic_threshold: float,
    distance_metric: str = "cosine",
    sentence_delimiters: List[str] = [".", "!", "?", "\n"],
    distance_recorder: Optional[Dict] = None,
) -> List[str]:
    """
    根据句子间的语义距离和每个块的最大Token数来分割文本。
    新增: 可选的 distance_recorder 用于记录分割过程中的详细距离数据。
    """
    if not text:
        return []

    # 1. 将文本分割成句子
    regex_pattern = "|".join(map(re.escape, sentence_delimiters))
    sentences_with_delimiters = []
    start_index = 0
    for match in re.finditer(regex_pattern, text):
        sentence = text[start_index:match.end()].strip()
        if sentence:
            sentences_with_delimiters.append(sentence)
        start_index = match.end()
    last_part = text[start_index:].strip()
    if last_part:
        sentences_with_delimiters.append(last_part)

    if not sentences_with_delimiters:
        if text.strip():
             single_sentence_tokens = tokenizer.encode(text.strip())
             if len(single_sentence_tokens) <= max_tokens:
                 return [text.strip()]
             else:
                 logging.warning(f"单个句子超过 max_tokens ({len(single_sentence_tokens)} > {max_tokens})。将其作为一个块返回。")
                 return [text.strip()]
        else:
            return []

    # 2. 批量获取所有句子的嵌入向量
    try:
        logging.info(f"正在为 {len(sentences_with_delimiters)} 个句子批量生成嵌入向量...")
        sentence_embeddings = embedding_function(sentences_with_delimiters)
        logging.info("批量嵌入向量生成完成。")
        if len(sentence_embeddings) != len(sentences_with_delimiters):
             raise ValueError("返回的嵌入向量数量与句子数量不匹配。")
    except Exception as e:
        logging.error(f"为句子生成批量嵌入向量时出错: {e}")
        logging.warning("由于嵌入过程出错，将回退到非语义分割。")
        # 这里可以调用一个非语义的分割函数作为备用方案
        # from .utils import split_text
        # return split_text(text, tokenizer, max_tokens)
        return []

    chunks = []
    current_chunk_sentences = []
    current_chunk_tokens = 0
    current_chunk_distances = []

    # 处理第一个句子
    first_sentence = sentences_with_delimiters[0]
    first_sentence_tokens = len(tokenizer.encode(" " + first_sentence))
    if first_sentence_tokens > max_tokens:
         logging.warning(f"第一个句子超过 max_tokens ({first_sentence_tokens} > {max_tokens})。用它开始第一个块。")
         current_chunk_sentences.append(first_sentence)
         if len(sentences_with_delimiters) == 1:
             chunks.append(" ".join(current_chunk_sentences))
             current_chunk_sentences = []
    else:
        current_chunk_sentences.append(first_sentence)
        current_chunk_tokens = first_sentence_tokens

    # 3. 遍历句子并决定块的边界
    for i in range(1, len(sentences_with_delimiters)):
        current_sentence = sentences_with_delimiters[i]
        current_sentence_tokens = len(tokenizer.encode(" " + current_sentence))

        # 处理当前句子本身过长的情况
        if current_sentence_tokens > max_tokens:
            logging.warning(f"句子 {i} 超过 max_tokens ({current_sentence_tokens} > {max_tokens})。将其视为一个独立的块。")
            if current_chunk_sentences:
                if distance_recorder is not None:
                    avg_dist = np.mean(current_chunk_distances) if current_chunk_distances else 0.0
                    chunk_record = {
                        'chunk_text': " ".join(current_chunk_sentences),
                        'distances_between_sentences': [float(d) for d in current_chunk_distances],
                        'average_distance': float(avg_dist),
                        'split_info': {'reason': 'followed_by_long_sentence'}
                    }
                    distance_recorder.setdefault('chunks', []).append(chunk_record)
                chunks.append(" ".join(current_chunk_sentences))
            
            if distance_recorder is not None:
                chunk_record = {
                    'chunk_text': current_sentence,
                    'distances_between_sentences': [],
                    'average_distance': 0.0,
                    'split_info': {'reason': 'single_long_sentence'}
                }
                distance_recorder.setdefault('chunks', []).append(chunk_record)
            chunks.append(current_sentence)
            current_chunk_sentences = []
            current_chunk_tokens = 0
            current_chunk_distances = []
            continue

        # 计算与前一个句子的语义距离
        prev_sentence_embedding = sentence_embeddings[i-1]
        current_sentence_embedding = sentence_embeddings[i]
        
        # 假设 distances_from_embeddings 在同一个文件中
        distance = distances_from_embeddings(
            prev_sentence_embedding, [current_sentence_embedding], distance_metric
        )[0]

        # 检查是否需要切分
        split_due_to_semantic = distance > semantic_threshold
        split_due_to_length = (current_chunk_tokens + current_sentence_tokens) > max_tokens

        if split_due_to_semantic or split_due_to_length:
            if current_chunk_sentences:
                 if distance_recorder is not None:
                    avg_dist = np.mean(current_chunk_distances) if current_chunk_distances else 0.0
                    split_reason = "semantic" if split_due_to_semantic else "length"
                    chunk_record = {
                        'chunk_text': " ".join(current_chunk_sentences),
                        'distances_between_sentences': [float(d) for d in current_chunk_distances],
                        'average_distance': float(avg_dist),
                        'split_info': {
                            'reason': split_reason,
                            'triggering_distance': float(distance) if split_due_to_semantic else None,
                            'next_sentence_preview': current_sentence[:80] + '...' # 添加预览而非全文
                        }
                    }
                    distance_recorder.setdefault('chunks', []).append(chunk_record)
                 chunks.append(" ".join(current_chunk_sentences))
            
            current_chunk_sentences = [current_sentence]
            current_chunk_tokens = current_sentence_tokens
            current_chunk_distances = []
        else:
            current_chunk_sentences.append(current_sentence)
            current_chunk_tokens += current_sentence_tokens
            current_chunk_distances.append(distance)

    # 添加最后一个块
    if current_chunk_sentences:
        if distance_recorder is not None:
            avg_dist = np.mean(current_chunk_distances) if current_chunk_distances else 0.0
            chunk_record = {
                'chunk_text': " ".join(current_chunk_sentences),
                'distances_between_sentences': [float(d) for d in current_chunk_distances],
                'average_distance': float(avg_dist),
                'split_info': {'reason': 'end_of_text'}
            }
            distance_recorder.setdefault('chunks', []).append(chunk_record)
        chunks.append(" ".join(current_chunk_sentences))

    return [chunk for chunk in chunks if chunk]


def distances_from_embeddings(
    query_embedding: List[float],
    embeddings: List[List[float]],
    distance_metric: str = "cosine",
) -> List[float]:
    """
    Calculates the distances between a query embedding and a list of embeddings.

    Args:
        query_embedding (List[float]): The query embedding.
        embeddings (List[List[float]]): A list of embeddings to compare against the query embedding.
        distance_metric (str, optional): The distance metric to use for calculation. Defaults to 'cosine'.

    Returns:
        List[float]: The calculated distances between the query embedding and the list of embeddings.
    """
    distance_metrics = {
        "cosine": spatial.distance.cosine,
        "L1": spatial.distance.cityblock,
        "L2": spatial.distance.euclidean,
        "Linf": spatial.distance.chebyshev,
    }

    if distance_metric not in distance_metrics:
        raise ValueError(
            f"Unsupported distance metric '{distance_metric}'. Supported metrics are: {list(distance_metrics.keys())}"
        )

    distances = [
        distance_metrics[distance_metric](query_embedding, embedding)
        for embedding in embeddings
    ]

    return distances


def get_node_list(node_dict: Dict[int, Node]) -> List[Node]:
    """
    Converts a dictionary of node indices to a sorted list of nodes.

    Args:
        node_dict (Dict[int, Node]): Dictionary of node indices to nodes.

    Returns:
        List[Node]: Sorted list of nodes.
    """
    indices = sorted(node_dict.keys())
    node_list = [node_dict[index] for index in indices]
    return node_list


def get_embeddings(node_list: List[Node], embedding_model: str) -> List:
    """
    Extracts the embeddings of nodes from a list of nodes.

    Args:
        node_list (List[Node]): List of nodes.
        embedding_model (str): The name of the embedding model to be used.

    Returns:
        List: List of node embeddings.
    """
    return [node.embeddings[embedding_model] for node in node_list]


def get_children(node_list: List[Node]) -> List[Set[int]]:
    """
    Extracts the children of nodes from a list of nodes.

    Args:
        node_list (List[Node]): List of nodes.

    Returns:
        List[Set[int]]: List of sets of node children indices.
    """
    return [node.children for node in node_list]


def get_text(node_list: List[Node]) -> str:
    """
    Generates a single text string by concatenating the text from a list of nodes.

    Args:
        node_list (List[Node]): List of nodes.

    Returns:
        str: Concatenated text.
    """
    text = ""
    for node in node_list:
        text += f"{' '.join(node.text.splitlines())}"
        text += "\n\n"
    return text


def indices_of_nearest_neighbors_from_distances(distances: List[float]) -> np.ndarray:
    """
    Returns the indices of nearest neighbors sorted in ascending order of distance.

    Args:
        distances (List[float]): A list of distances between embeddings.

    Returns:
        np.ndarray: An array of indices sorted by ascending distance.
    """
    return np.argsort(distances)