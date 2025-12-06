import logging
import tiktoken
import numpy as np
from typing import Dict, List, Optional, Set, Tuple, Union
from .tree_structures import Node, Tree
from .utils import get_embeddings, get_text

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)


class TreeRetrieverConfig:
    def __init__(
        self,
        tokenizer=None,
        threshold=0.5,
        top_k=5,
        selection_mode="top_k",
        context_embedding_model=None,
        embedding_model=None,
        num_layers=None,
        start_layer=None,
    ):
        self.tokenizer = tokenizer or tiktoken.get_encoding("cl100k_base")
        self.threshold = threshold
        self.top_k = top_k
        self.selection_mode = selection_mode
        self.context_embedding_model = context_embedding_model
        self.embedding_model = embedding_model
        self.num_layers = num_layers
        self.start_layer = start_layer

    def log_config(self):
        config_summary = (
            "TreeRetrieverConfig:\n"
            f"  Tokenizer: {self.tokenizer}\n"
            f"  Threshold: {self.threshold}\n"
            f"  Top K: {self.top_k}\n"
            f"  Selection Mode: {self.selection_mode}\n"
            f"  Context Embedding Model: {self.context_embedding_model}\n"
            f"  Embedding Model: {self.embedding_model.__class__.__name__ if self.embedding_model else 'None'}\n"
            f"  Num Layers: {self.num_layers}\n"
            f"  Start Layer: {self.start_layer}"
        )
        return config_summary


class TreeRetriever:
    def __init__(self, config: TreeRetrieverConfig, tree: Tree):
        self.config = config
        self.tree = tree
        
        self.tokenizer = config.tokenizer
        self.threshold = config.threshold
        self.top_k = config.top_k
        self.selection_mode = config.selection_mode
        self.context_embedding_model = config.context_embedding_model
        self.embedding_model = config.embedding_model

        # --- 动态注入 'layer' 属性以兼容旧树 ---
        if self.tree and self.tree.all_nodes:
            any_node = next(iter(self.tree.all_nodes.values()))
            if not hasattr(any_node, 'layer'):
                logging.info("检测到加载的树中节点缺少 'layer' 属性。正在动态注入...")
                
                for layer_id, nodes_in_layer in self.tree.layer_to_nodes.items():
                    for node in nodes_in_layer:
                        node.layer = layer_id
                
                missing_layer_nodes = [node for node in self.tree.all_nodes.values() if not hasattr(node, 'layer')]
                if missing_layer_nodes:
                    logging.warning(f"发现 {len(missing_layer_nodes)} 个节点不在 'layer_to_nodes' 字典中。将尝试从子节点推断层级。")
                    for _ in range(self.tree.get_max_depth() + 1):
                        nodes_inferred_in_pass = 0
                        for node in missing_layer_nodes:
                             if hasattr(node, 'layer'): continue
                             if node.children:
                                 try:
                                     first_child = self.tree.all_nodes[next(iter(node.children))]
                                     if hasattr(first_child, 'layer'):
                                         node.layer = first_child.layer + 1
                                         nodes_inferred_in_pass += 1
                                 except (KeyError, StopIteration):
                                     pass
                        if nodes_inferred_in_pass == 0:
                            break

                logging.info("'layer' 属性注入完成。")
        # --- 注入结束 ---

        if self.tree is None or not self.tree.layer_to_nodes:
            self.actual_num_layers = 0
            self.max_layer_index = -1
        else:
            self.max_layer_index = max(self.tree.layer_to_nodes.keys())
            self.actual_num_layers = self.max_layer_index + 1
            
        logging.info(f"检索器已加载树。检测到实际层数: {self.actual_num_layers} (最高层索引: {self.max_layer_index})")

        if self.config.start_layer is None:
            self.start_layer = self.max_layer_index
        else:
            if self.config.start_layer > self.max_layer_index:
                logging.warning(
                    f"配置的 start_layer ({self.config.start_layer}) "
                    f"超过了树的最高层索引 ({self.max_layer_index})。将自动修正为最高层。"
                )
                self.start_layer = self.max_layer_index
            else:
                self.start_layer = self.config.start_layer
        
        if self.config.num_layers is None:
            self.num_layers = self.start_layer + 1
        else:
            self.num_layers = self.config.num_layers

        logging.info(f"检索器配置已校准: 将从第 {self.start_layer} 层开始，遍历 {self.num_layers} 层。")

    def create_embedding(self, text: str) -> Optional[np.ndarray]:
        """为给定文本创建嵌入，并进行健壮的错误处理。"""
        if not self.embedding_model:
            raise ValueError("Embedding model is not initialized in TreeRetriever.")
        
        try:
            embedding = self.embedding_model.create_embedding(text)
            if embedding is None or not hasattr(embedding, '__len__') or len(embedding) == 0:
                logging.error(f"未能为文本创建有效嵌入: '{text[:100]}...'")
                return None
            return np.array(embedding, dtype=np.float32)
        except Exception as e:
            logging.error(f"为文本创建嵌入时发生异常: '{text[:100]}...': {e}")
            return None

    def _get_embeddings(self, nodes: List[Node]) -> Tuple[np.ndarray, List[Node]]:
        """获取节点的嵌入，并过滤掉无效的嵌入。"""
        valid_embeddings = []
        valid_nodes = []
        expected_dim = None

        for node in nodes:
            embedding = get_embeddings([node], self.context_embedding_model)[0]
            
            if embedding is not None and hasattr(embedding, '__len__') and len(embedding) > 0:
                if expected_dim is None:
                    expected_dim = len(embedding)
                
                if len(embedding) == expected_dim:
                    valid_embeddings.append(embedding)
                    valid_nodes.append(node)
                else:
                    logging.warning(f"节点 {node.index} 的嵌入维度 ({len(embedding)}) "
                                    f"与预期维度 ({expected_dim}) 不符，已跳过。")
            else:
                logging.warning(f"节点 {node.index} 存在无效或空的嵌入，已跳过。")

        if not valid_embeddings:
            dim = self.embedding_model.get_embedding_dim() if hasattr(self.embedding_model, 'get_embedding_dim') and self.embedding_model.get_embedding_dim() is not None else 1024
            dim = expected_dim if expected_dim is not None else dim
            return np.empty((0, dim)), []

        return np.array(valid_embeddings, dtype=np.float32), valid_nodes

    def retrieve_from_layer(
        self, query_embedding: np.ndarray, layer_nodes: List[Node]
    ) -> List[Node]:
        
        node_embeddings, valid_layer_nodes = self._get_embeddings(layer_nodes)
        
        if not valid_layer_nodes:
            return []
        
        if query_embedding is None or not np.all(np.isfinite(query_embedding)):
            logging.warning("查询嵌入无效或包含非限定值。无法进行检索。")
            return []
            
        similarities = np.dot(node_embeddings, query_embedding.T).flatten()

        if self.selection_mode == "top_k":
            actual_top_k = min(self.top_k, len(valid_layer_nodes))
            top_k_indices = np.argsort(similarities)[-actual_top_k :][::-1]
            return [valid_layer_nodes[i] for i in top_k_indices]
        elif self.selection_mode == "threshold":
            return [
                valid_layer_nodes[i]
                for i, sim in enumerate(similarities)
                if sim >= self.threshold
            ]
        else:
            raise ValueError(f"Invalid selection_mode: {self.selection_mode}")

    def retrieve_information(
        self,
        query: str,
        start_layer: int,
        num_layers: int,
        top_k: int,
        max_tokens: int,
    ) -> Tuple[List[Node], str]:
        if self.tree is None:
            raise ValueError("Tree is not built yet.")
        
        query_embedding = self.create_embedding(query)
        if query_embedding is None:
            logging.error(f"无法为查询生成嵌入，跳过本次检索。")
            return [], ""

        selected_nodes: List[Node] = []
        if start_layer not in self.tree.layer_to_nodes:
             logging.error(f"尝试从不存在的层 {start_layer} 开始检索。")
             return [], ""
        
        current_nodes = self.retrieve_from_layer(
            query_embedding, self.tree.layer_to_nodes[start_layer]
        )
        selected_nodes.extend(current_nodes)

        for i in range(num_layers - 1):
            next_layer_children = []
            for node in current_nodes:
                if node.children:
                    next_layer_children.extend(
                        [self.tree.all_nodes[child_idx] for child_idx in node.children if child_idx in self.tree.all_nodes]
                    )
            if not next_layer_children:
                break
            current_nodes = self.retrieve_from_layer(query_embedding, list(set(next_layer_children)))
            selected_nodes.extend(current_nodes)

        unique_selected_nodes = list(dict.fromkeys(selected_nodes))

        context_text = ""
        for node in unique_selected_nodes:
            node_text = get_text([node]) + "\n"
            if (len(self.tokenizer.encode(context_text)) + len(self.tokenizer.encode(node_text))) <= max_tokens:
                context_text += node_text
            else:
                break
        return unique_selected_nodes, context_text

    def retrieve(
        self,
        question,
        start_layer: int = None,
        num_layers: int = None,
        top_k: int = None,
        max_tokens: int = 3500,
        collapse_tree: bool = True,
        return_layer_information: bool = False,
    ):
        start_layer = start_layer if start_layer is not None else self.start_layer
        num_layers = num_layers if num_layers is not None else self.num_layers
        top_k = top_k if top_k is not None else self.top_k

        if start_layer > self.max_layer_index:
             logging.warning(
                    f"传入的 start_layer ({start_layer}) "
                    f"超过了树的最高层索引 ({self.max_layer_index})。将自动修正为最高层。"
                )
             start_layer = self.max_layer_index

        if self.tree is None:
            raise ValueError("Tree is not built yet.")

        if collapse_tree:
            query_embedding = self.create_embedding(question)
            if query_embedding is None:
                logging.error(f"无法为查询生成嵌入，跳过本次检索。")
                if return_layer_information: return "", {}
                return "", []
            
            all_nodes = list(self.tree.all_nodes.values())
            node_embeddings, valid_nodes = self._get_embeddings(all_nodes)

            if not valid_nodes:
                logging.warning("树中没有任何有效的节点可供检索。")
                if return_layer_information: return "", {}
                return "", []
            
            similarities = np.dot(node_embeddings, query_embedding.T).flatten()
            selected_nodes_with_scores = sorted([(node, similarities[i]) for i, node in enumerate(valid_nodes)], key=lambda x: x[1], reverse=True)

            context_text, final_selected_nodes, layer_info = "", [], {}
            for node, score in selected_nodes_with_scores:
                node_text = get_text([node]) + "\n"
                # Check if node has 'layer' attribute before accessing it
                if return_layer_information and not hasattr(node, 'layer'):
                     logging.warning(f"节点 {node.index} 缺少 'layer' 属性，无法统计层级信息。")

                if (len(self.tokenizer.encode(context_text)) + len(self.tokenizer.encode(node_text))) <= max_tokens:
                    context_text += node_text
                    final_selected_nodes.append(node)
                    if return_layer_information and hasattr(node, 'layer'):
                        layer = node.layer
                        layer_info[layer] = layer_info.get(layer, 0) + 1
                else:
                    break
            
            if return_layer_information:
                return context_text, layer_info
            return context_text, final_selected_nodes

        else: # Tree Traversal
            selected_nodes, context = self.retrieve_information(
                question, start_layer, num_layers, top_k, max_tokens
            )
            if return_layer_information:
                layer_info = {}
                for node in selected_nodes:
                    if hasattr(node, 'layer'):
                        layer = node.layer
                        layer_info[layer] = layer_info.get(layer, 0) + 1
                    else:
                        logging.warning(f"节点 {node.index} 缺少 'layer' 属性，无法统计层级信息。")
                return context, layer_info
            return context, selected_nodes