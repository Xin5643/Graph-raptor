import copy
import logging
import os
from abc import ABC,abstractmethod 
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Dict, List, Optional, Set, Tuple, Callable # 确保 Callable 等导入

import openai
import tiktoken
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .EmbeddingModels import BaseEmbeddingModel, OpenAIEmbeddingModel
from .SummarizationModels import (BaseSummarizationModel,
                                  GPT3TurboSummarizationModel)
from .tree_structures import Node, Tree
from .utils import (distances_from_embeddings, get_children, get_embeddings,
                    get_node_list, get_text,
                    indices_of_nearest_neighbors_from_distances, split_text,split_text_semantic)

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class TreeBuilderConfig:
    def __init__(
        self,
        tokenizer=None,
        max_tokens=None,
        num_layers=None,
        threshold=None,
        top_k=None,
        selection_mode=None,
        summarization_length=None,
        summarization_model=None,
        embedding_models=None, # 修改默认值为 None，在构建时再处理
        cluster_embedding_model=None, # 修改默认值为 None
    ):
        if tokenizer is None:
            tokenizer = tiktoken.get_encoding("cl100k_base")
        self.tokenizer = tokenizer

        if max_tokens is None:
            max_tokens = 100
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer and at least 1")
        self.max_tokens = max_tokens

        if num_layers is None:
            num_layers = 5
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be an integer and at least 1")
        self.num_layers = num_layers

        if threshold is None:
            threshold = 0.5
        if not isinstance(threshold, (int, float)) or not (0 <= threshold <= 1):
            raise ValueError("threshold must be a number between 0 and 1")
        self.threshold = threshold

        if top_k is None:
            top_k = 5
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer and at least 1")
        self.top_k = top_k

        if selection_mode is None:
            selection_mode = "top_k"
        if selection_mode not in ["top_k", "threshold"]:
            raise ValueError("selection_mode must be either 'top_k' or 'threshold'")
        self.selection_mode = selection_mode

        if summarization_length is None:#修改父节点token树
            summarization_length = 100
        self.summarization_length = summarization_length

        if summarization_model is None:
            summarization_model = GPT3TurboSummarizationModel() # 假设这个类存在且正确
        if not isinstance(summarization_model, BaseSummarizationModel):
            raise ValueError(
                "summarization_model must be an instance of BaseSummarizationModel"
            )
        self.summarization_model = summarization_model

        # embedding_models 和 cluster_embedding_model 在 RetrievalAugmentationConfig 中处理和传递
        if embedding_models is None:
            # 这个默认值可能在 RetrievalAugmentationConfig 中设置更合适
            # from .EmbeddingModels import OpenAIEmbeddingModel # 延迟导入
            # logging.warning("No embedding_models provided to TreeBuilderConfig, defaulting to OpenAI. This might be overridden by RetrievalAugmentationConfig.")
            # embedding_models = {"OpenAI": OpenAIEmbeddingModel()}
            pass # 让 RetrievalAugmentationConfig 负责提供
        self.embedding_models = embedding_models

        if cluster_embedding_model is None and self.embedding_models:
            # logging.warning("No cluster_embedding_model provided, defaulting to the first key in embedding_models if available.")
            # cluster_embedding_model = next(iter(self.embedding_models))
            pass # 让 RetrievalAugmentationConfig 负责提供
        self.cluster_embedding_model = cluster_embedding_model

    def log_config(self):
        config_log = """
        TreeBuilderConfig:
            Tokenizer: {tokenizer}
            Max Tokens: {max_tokens}
            Num Layers: {num_layers}
            Threshold: {threshold}
            Top K: {top_k}
            Selection Mode: {selection_mode}
            Summarization Length: {summarization_length}
            Summarization Model: {summarization_model}
            Embedding Models: {embedding_models}
            Cluster Embedding Model: {cluster_embedding_model}
        """.format(
            tokenizer=self.tokenizer,
            max_tokens=self.max_tokens,
            num_layers=self.num_layers,
            threshold=self.threshold,
            top_k=self.top_k,
            selection_mode=self.selection_mode,
            summarization_length=self.summarization_length,
            summarization_model=self.summarization_model,
            embedding_models=self.embedding_models,
            cluster_embedding_model=self.cluster_embedding_model,
        )
        return config_log


class TreeBuilder(ABC): # 继承自 ABC
    """
    The TreeBuilder class is responsible for building a hierarchical text abstraction
    structure, known as a "tree," using summarization models and
    embedding models.
    """
    def __init__(self, config: TreeBuilderConfig) -> None: # 添加类型提示
        if config.embedding_models is None or config.cluster_embedding_model is None:
             raise ValueError("TreeBuilder requires embedding_models and cluster_embedding_model to be set in the config.")
        if config.cluster_embedding_model not in config.embedding_models:
            raise ValueError(
                f"cluster_embedding_model '{config.cluster_embedding_model}' "
                f"must be a key in the embedding_models dictionary: {list(config.embedding_models.keys())}"
            )
        for model_name, model_instance in config.embedding_models.items():
            if not isinstance(model_instance, BaseEmbeddingModel):
                raise ValueError(f"Embedding model '{model_name}' is not an instance of BaseEmbeddingModel.")


        self.tokenizer = config.tokenizer
        self.max_tokens = config.max_tokens
        self.num_layers = config.num_layers
        self.top_k = config.top_k
        self.threshold = config.threshold
        self.selection_mode = config.selection_mode
        self.summarization_length = config.summarization_length
        self.summarization_model = config.summarization_model
        self.embedding_models = config.embedding_models
        self.cluster_embedding_model = config.cluster_embedding_model

        logging.info(
            f"Successfully initialized TreeBuilder with Config {config.log_config()}"
        )

    def _create_embeddings_for_texts(self, texts: List[str], model_name: str) -> List[List[float]]:
        """Helper to get embeddings for a list of texts using a specific model, preferring batch."""
        model = self.embedding_models[model_name]
        if hasattr(model, 'create_embeddings_batch'):
            # logging.debug(f"Using batch embedding for model {model_name} for {len(texts)} texts.")
            return model.create_embeddings_batch(texts)
        else:
            # logging.debug(f"Using single embedding (sequentially) for model {model_name} for {len(texts)} texts.")
            return [model.create_embedding(text) for text in texts]


    # --- 修改 create_node 以接受预计算的嵌入 ---
    def create_node_with_precomputed_embeddings(
        self,
        index: int,
        text: str,
        # 字典，键是 embedding_model的名称，值是该模型的嵌入向量
        precomputed_embeddings: Dict[str, List[float]],
        children_indices: Optional[Set[int]] = None
    ) -> Tuple[int, Node]:
        """
        Creates a new node with precomputed embeddings.
        """
        if children_indices is None:
            children_indices = set()
        # 确保所有配置的嵌入模型都有预计算的嵌入提供
        for model_name_key in self.embedding_models.keys():
            if model_name_key not in precomputed_embeddings:
                raise ValueError(f"Missing precomputed embedding for model '{model_name_key}' for node index {index}")

        return (index, Node(text, index, children_indices, precomputed_embeddings))

    # --- 保留原始的 create_node，用于摘要节点等不需要预先批量嵌入的情况 ---
    def create_node(
        self, index: int, text: str, children_indices: Optional[Set[int]] = None
    ) -> Tuple[int, Node]:
        """Creates a new node with the given index, text, and (optionally) children indices.
           Embeddings are computed here.
        """
        if children_indices is None:
            children_indices = set()
        # logging.debug(f"Creating node {index}, computing embeddings for text (len: {len(text)})...")
        node_embeddings = { # Renamed to node_embeddings to avoid conflict
            model_name: model.create_embedding(text)
            for model_name, model in self.embedding_models.items()
        }
        return (index, Node(text, index, children_indices, node_embeddings))


    def create_embedding(self, text) -> List[float]: # 这个方法现在主要给 get_relevant_nodes 用
        return self.embedding_models[self.cluster_embedding_model].create_embedding(
            text
        )

    def summarize(self, context, max_tokens=150) -> str:
        return self.summarization_model.summarize(context, max_tokens)

    def get_relevant_nodes(self, current_node, list_nodes) -> List[Node]:
        # 获取 list_nodes 中每个节点的用于聚类的嵌入
        target_embeddings = get_embeddings(list_nodes, self.cluster_embedding_model)
        # 获取 current_node 的用于聚类的嵌入
        current_node_embedding = current_node.embeddings.get(self.cluster_embedding_model)

        if current_node_embedding is None:
            logging.error(f"Node {current_node.index} is missing the cluster embedding for model '{self.cluster_embedding_model}'")
            # Fallback or raise error. For now, return empty list.
            return []

        distances = distances_from_embeddings(current_node_embedding, target_embeddings)
        indices = indices_of_nearest_neighbors_from_distances(distances)

        best_indices = []
        if self.selection_mode == "threshold":
            
            logging.warning("Selection mode 'threshold' in get_relevant_nodes might need adjustment based on whether 'distances' are true distances (lower is better) or similarities (higher is better). Current logic: distance > threshold.")
            best_indices = [index for index in indices if distances[index] > self.threshold]

        elif self.selection_mode == "top_k":
            best_indices = indices[: self.top_k]

        nodes_to_add = [list_nodes[idx] for idx in best_indices if idx < len(list_nodes)] # 添加边界检查

        return nodes_to_add



    def build_from_text(self, text: str, use_multithreading: bool = True, use_semantic_splitting: bool = False, semantic_threshold: float = 0.5, distance_recorder: Optional[Dict] = None) -> Tree:
        chunks: List[str] = []
        if use_semantic_splitting:
            logging.info(f"尝试使用语义分割，阈值: {semantic_threshold}")
            embedding_model_instance = self.embedding_models.get(self.cluster_embedding_model)
            if not embedding_model_instance:
                 logging.error(f"聚类嵌入模型 '{self.cluster_embedding_model}' 未找到。")
                 raise ValueError(f"聚类嵌入模型 '{self.cluster_embedding_model}' 未找到。")

            if hasattr(embedding_model_instance, 'create_embeddings_batch'):
                def batch_embedding_func_for_split(texts_to_embed: List[str]) -> List[List[float]]:
                    try:
                        return embedding_model_instance.create_embeddings_batch(texts_to_embed)
                    except Exception as e_embed_split:
                        logging.error(f"在语义分割期间批量嵌入失败: {e_embed_split}", exc_info=True)
                        raise
                
                # 在这里将 distance_recorder 传递下去
                chunks = split_text_semantic(
                    text=text, tokenizer=self.tokenizer, max_tokens=self.max_tokens,
                    embedding_function=batch_embedding_func_for_split,
                    semantic_threshold=semantic_threshold,
                    distance_recorder=distance_recorder 
                )
            else:
                logging.error(f"嵌入模型 {self.cluster_embedding_model} 缺少 'create_embeddings_batch' 方法。语义分割将回退。")
                use_semantic_splitting = False

        if not use_semantic_splitting:
            logging.info("使用基于Token的分割方法。")
            chunks = split_text(text, self.tokenizer, self.max_tokens)

        logging.info(f"文本被分割成 {len(chunks)} 个块。")
        if not chunks:
            logging.warning("文本没有生成任何块。返回一个空树。")
            return Tree({}, {}, {}, self.num_layers, {})


        logging.info("Creating Leaf Nodes...")
        leaf_nodes: Dict[int, Node] = {}

        # --- 为所有叶节点的 chunks 批量获取所有需要的嵌入 ---
        # 1. 收集所有 chunk 文本
        all_chunk_texts = chunks # chunks 已经是文本列表了

        # 2. 为每个配置的嵌入模型批量计算这些 chunk 文本的嵌入
        all_precomputed_embeddings_for_chunks: Dict[str, List[List[float]]] = {}
        for model_name in self.embedding_models.keys():
            logging.info(f"Batch embedding {len(all_chunk_texts)} leaf node chunks using model: {model_name}...")
            # _create_embeddings_for_texts 内部会选择批量或单次
            all_precomputed_embeddings_for_chunks[model_name] = self._create_embeddings_for_texts(all_chunk_texts, model_name)
            logging.info(f"Completed batch embedding for model: {model_name}.")


        # 3. 创建叶节点，传入预计算的嵌入
        # 这里不再适合用 self.multithreaded_create_leaf_nodes，因为它内部是单个create_node
        # 如果需要多线程，需要重写一个 multithreaded_create_leaf_nodes_with_precomputed
        if use_multithreading:
            logging.info("Creating leaf nodes with precomputed embeddings (multithreaded)...")
            with ThreadPoolExecutor() as executor:
                future_to_index = {}
                for index, text_chunk in enumerate(all_chunk_texts):
                    # 为当前 chunk 提取其对应的所有模型的嵌入
                    current_chunk_precomputed_embeddings = {
                        model_name: all_precomputed_embeddings_for_chunks[model_name][index]
                        for model_name in self.embedding_models.keys()
                    }
                    future = executor.submit(self.create_node_with_precomputed_embeddings,
                                             index,
                                             text_chunk,
                                             current_chunk_precomputed_embeddings,
                                             None) # children_indices is None for leaves
                    future_to_index[future] = index

                for future in as_completed(future_to_index):
                    idx, node = future.result()
                    leaf_nodes[idx] = node
        else:
            logging.info("Creating leaf nodes with precomputed embeddings (single-threaded)...")
            for index, text_chunk in enumerate(all_chunk_texts):
                current_chunk_precomputed_embeddings = {
                    model_name: all_precomputed_embeddings_for_chunks[model_name][index]
                    for model_name in self.embedding_models.keys()
                }
                _idx, node = self.create_node_with_precomputed_embeddings(
                    index, text_chunk, current_chunk_precomputed_embeddings
                )
                leaf_nodes[index] = node

        layer_to_nodes = {0: list(leaf_nodes.values())}
        logging.info(f"Created {len(leaf_nodes)} Leaf Nodes with precomputed embeddings.")

        all_nodes = copy.deepcopy(leaf_nodes)
        # 注意：construct_tree 内部的 create_node (用于摘要节点) 仍然会自己计算嵌入，
        # 这是期望的行为，因为摘要文本是新生成的。
        root_nodes = self.construct_tree(leaf_nodes, all_nodes, layer_to_nodes, use_multithreading=use_multithreading) #传递use_multithreading

        actual_num_layers = self.num_layers
        if not root_nodes and layer_to_nodes: # 如果没有根节点，但有其他层
            # 找到实际的最高层
            actual_max_layer = 0
            if layer_to_nodes:
                actual_max_layer = max(k for k, v in layer_to_nodes.items() if v) # 确保层非空
            actual_num_layers = actual_max_layer + 1


        tree = Tree(all_nodes, root_nodes, leaf_nodes, actual_num_layers, layer_to_nodes)
        return tree




    @abstractmethod
    def construct_tree(
        self,
        current_level_nodes: Dict[int, Node], # 应该是叶节点字典开始
        all_tree_nodes: Dict[int, Node],
        layer_to_nodes: Dict[int, List[Node]],
        use_multithreading: bool = True, # 添加参数
    ) -> Dict[int, Node]:
        pass