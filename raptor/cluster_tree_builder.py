import logging
import numpy as np
from typing import Dict, List, Tuple
from .tree_builder import TreeBuilder, TreeBuilderConfig
from .tree_structures import Node
from .utils import get_text, get_embeddings
from .cluster_utils import perform_clustering

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)

class ClusterTreeConfig(TreeBuilderConfig):
    def __init__(self, clustering_params=None, **kwargs):
        super().__init__(**kwargs)
        self.clustering_params = clustering_params or {}

class ClusterTreeBuilder(TreeBuilder):
    def __init__(self, config) -> None:
        super().__init__(config)
        
        if hasattr(config, "clustering_params"):
             self.clustering_params = config.clustering_params
        else:
             self.clustering_params = {}
        
        self.max_cluster_size = self.clustering_params.get("max_cluster_size", 100)
        self.k_step = self.clustering_params.get("k_step", 5)
        self.base_k = self.clustering_params.get("k", 10)

    def construct_tree(
        self,
        current_level_nodes: Dict[int, Node],
        all_tree_nodes: Dict[int, Node],
        layer_to_nodes: Dict[int, List[Node]],
        use_multithreading: bool = True,
    ) -> Tuple[Dict[int, Node], Dict]:
        
        logging.info("Using Graph Clustering (Leiden) for Tree Construction")

        next_layer_nodes = list(current_level_nodes.values())
        layer_to_nodes[0] = next_layer_nodes 
        
        layer_count = 0
        total_tokens_summarized = 0
        total_summary_tokens = 0
        
        while len(next_layer_nodes) > 1 and layer_count < self.num_layers:
            logging.info(f"Constructing Layer {layer_count}: {len(next_layer_nodes)} nodes")
            
            # 自适应 k 值计算
            current_k = self.base_k + (layer_count * self.k_step)
            
            # 调用递归聚类
            grouped_nodes_list = self._cluster_once(next_layer_nodes, layer_count, k_override=current_k)
            
            # 收敛检测
            if len(grouped_nodes_list) == len(next_layer_nodes) and layer_count > 0:
                 logging.info("Clustering converged (no reduction). Stopping.")
                 break
            
            new_parent_nodes = []
            start_index = max(all_tree_nodes.keys()) + 1 if all_tree_nodes else 0
            
            for i, group_nodes in enumerate(grouped_nodes_list):
                cluster_text = get_text(group_nodes)
                
                # 统计 Token
                input_tokens = len(self.tokenizer.encode(cluster_text))
                total_tokens_summarized += input_tokens

                # 生成摘要
                summary_output = self.summarize(cluster_text, max_tokens=self.summarization_length)
                
                # 兼容性处理：如果返回元组则解包
                if isinstance(summary_output, tuple):
                    summary = summary_output[0]
                else:
                    summary = summary_output

                output_tokens = len(self.tokenizer.encode(summary))
                total_summary_tokens += output_tokens

                new_node_index = start_index + i
                child_indices = {node.index for node in group_nodes}
                
                _, new_node = self.create_node(new_node_index, summary, child_indices)
                
                all_tree_nodes[new_node_index] = new_node
                new_parent_nodes.append(new_node)

            layer_count += 1
            layer_to_nodes[layer_count] = new_parent_nodes
            next_layer_nodes = new_parent_nodes
            
            if len(next_layer_nodes) <= 1:
                logging.info("Root node reached. Stopping.")
                break

        root_nodes = {n.index: n for n in next_layer_nodes}
        metrics = {
            "tokens_to_summarize": total_tokens_summarized,
            "tokens_from_summary": total_summary_tokens,
            "num_summary_nodes": len(all_tree_nodes) - len(current_level_nodes)
        }
        return root_nodes, metrics

    def _cluster_once(self, nodes: List[Node], layer_id: int, k_override: int = None) -> List[List[Node]]:
        """
        递归聚类函数：执行聚类，并对过大的簇进行递归拆分。
        """
        if len(nodes) == 0: return []
        
        # 1. 获取嵌入
        embeddings = np.array(get_embeddings(nodes, self.cluster_embedding_model))
        
        # 2. 设置参数
        k = k_override if k_override else self.base_k
        safe_k = min(k, len(nodes) - 1)
        if safe_k < 1: safe_k = 1
        
        resolution = self.clustering_params.get("resolution_base", 1.0)

        # 3. 执行 Leiden 聚类
        try:
            labels = perform_clustering(
                embeddings, 
                method=self.clustering_params.get("method", "leiden"), 
                k=safe_k, 
                resolution=resolution
            )
        except Exception as e:
            logging.warning(f"Clustering failed: {e}. Treating as single cluster.")
            return [nodes]

        # 4. 整理聚类结果
        unique_labels = np.unique(labels)
        clusters = []
        for label in unique_labels:
            indices = np.where(labels == label)[0]
            cluster_nodes = [nodes[i] for i in indices]
            clusters.append(cluster_nodes)

        # 5. 递归检查与死锁防护
        final_clusters = []
        
        for group_nodes in clusters:
            if len(group_nodes) > self.max_cluster_size:
                
                
                if len(group_nodes) >= len(nodes):
                    logging.warning(f"检测到聚类死锁：簇包含 {len(group_nodes)} 个节点，无法进一步拆分 (Max限制={self.max_cluster_size})。")
                    logging.warning("强制停止递归，保留该大簇。")
                    final_clusters.append(group_nodes)
                    continue
                # ==========================================================
                
                logging.info(f"正在拆分一个包含 {len(group_nodes)} 个节点的簇...")
                
                # 递归调用
                sub_groups = self._cluster_once(group_nodes, layer_id, k_override=k)
                final_clusters.extend(sub_groups)
            else:
                final_clusters.append(group_nodes)
                
        return final_clusters