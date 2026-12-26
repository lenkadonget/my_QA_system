# 该脚本用于: 向量存储和检索.

import torch.cuda
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库, 例如: 客户端, 数据类型, 检索请求, 排序器
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象, 即: 统一文档数据格式(含内容 + 元数据)
from langchain_core.documents import Document
# 导入 CrossEncoder，用于重排序和 NLI 判断 -> 优化检索结果的相关性排序.
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值 -> 作为Milvus的主键.
import hashlib
import sys, os

# from document_processor import *        # 导入自定义的文档加载和切分函数.


local_path = os.path.abspath(os.path.dirname(__file__))
print(f'local_path: {local_path}')  # D:\workspace\ai_30_bj\integrated_qa_system\rag_qa\core

# 2. 获取当前目录的上级目录.
rag_qa_path = os.path.abspath(os.path.dirname(local_path))
print(f'module_dir: {rag_qa_path}')  # D:\workspace\ai_30_bj\integrated_qa_system\rag_qa

# 3. 获取项目根目录的绝对路径.
project_root = os.path.dirname(rag_qa_path)
print(f'project_root: {project_root}')  # D:\workspace\ai_30_bj\integrated_qa_system

# 4. 将项目根目录加入系统路径, 确保跨目录导入自定义模块(例如: config, logger)...
sys.path.insert(0, project_root)
from base.config import config
from base.logger import logger


class VectorStore:
    def __init__(
            self,
            collection_name=config.MILVUS_COLLECTION_NAME,  # Milvus集合名 -> 类似于SQL的表名, 这里我们叫: edurag_final
            host=config.MILVUS_HOST,  # Milvus主机地址
            port=config.MILVUS_PORT,  # Milvus端口
            database=config.MILVUS_DATABASE_NAME  # Milvus数据库名
    ):
        self.collection_name = collection_name
        self.host = host
        self.port = port
        self.database = database

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f'使用设备: {self.device}')

        reranker_path = os.path.join(rag_qa_path, 'models', 'bge-reranker-large')  # 重排序
        self.reranker = CrossEncoder(reranker_path, device=self.device)

        m3_path = os.path.join(rag_qa_path, 'models', 'bge-m3')  # 生成文档和查询的向量表示.
        self.embedding_function = BGEM3EmbeddingFunction(
            model_name_or_path=m3_path,
            use_fp16=(self.device == 'cuda'),
            device=self.device,
        )
        self.dense_dim = self.embedding_function.dim['dense']

        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}", db_name=self.database)
        self._create_or_load_collection()

    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加 ID 字段，作为主键，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加 SPARSE_INVERTED_INDEX 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}  # 构建索引时,丢弃20%的低权重值(减少存储,噪声, 精度影响较小)
            )
            self.client.create_collection(collection_name=self.collection_name,
                                          schema=schema,
                                          index_params=index_params)
            logger.info(f"已创建集合: {self.collection_name}")
        else:
            logger.info(f"已加载集合 {self.collection_name}")
        self.client.load_collection(self.collection_name)

    def add_documents(self, documents):
        if not documents:
            logger.warning("documents 为空，跳过向量入库")
            return
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_function(texts)  # 生成文档和查询的向量表示.
        data = []
        for i, doc in enumerate(documents):
            # todo 修改点
            # doc_id = doc.metadata.get("id") or hashlib.md5(
            #     (doc.metadata.get("parent_id", "") + doc.page_content).encode("utf-8")
            # ).hexdigest()
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()  # 4.1 生成文档唯一的ID -> 文档哈希值
            sparse_vector = {}
            row = embeddings['sparse'][[i]]
            indics = row.indices
            values = row.data  # 非 零值的权重列表, 例如: [0.8, 0.5, 0.3]

            for idx, value in zip(indics, values):
                sparse_vector[idx] = value  # {10:0.8, 25:0.5, 50:0.3...}
            data.append({
                "id": text_hash,  # 唯一ID(md5哈希)
                "text": doc.page_content,  # 文档内容
                "dense_vector": embeddings["dense"][i],  # 稠密向量(BGE-M3生成)
                "sparse_vector": sparse_vector,  # 稀疏向量(组装后的字典形式)
                "parent_id": doc.metadata["parent_id"],  # 父文档ID(从元数据获取, 例如: doc_0_parent_0)
                "parent_content": doc.metadata["parent_content"],  # 父文档内容(从元数据获取, 用于: 上下文补充)
                "source": doc.metadata.get("source", "unknown"),  # 学科类别(从元数据获取, 例如: ai)
                "timestamp": doc.metadata.get("timestamp", "unknown")  # 时间戳(从元数据获取)
            })
        if data:
            self.client.upsert(collection_name=self.collection_name, data=data)
            logger.info(f'已插入/更新 {len(data)} 条数据到集合 {self.collection_name}')

        # 搜索

    def hybrid_search_with_reranker(self, query, k=config.RETRIEVAL_K, source_filter=None):
        query_embeddings = self.embedding_function([query])  # 生成文档和查询的向量表示.
        dense_query_vector = query_embeddings['dense'][0]
        sparse_query_vector = {}

        row = query_embeddings['sparse'][[0]]
        indices = row.indices
        values = row.data
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value
        filter_expr = f"source == '{source_filter}'" if source_filter else ""
        # 5. 构建稠密向量检索请求: 定义稠密向量的检索参数.
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],  # 查询向量, 列表格式.
            anns_field='dense_vector',  # 检索的向量字段
            param={'metric_type': 'IP', "params": {'nprobe': 10}},  # 内积相似度, 检索时访问的聚类数(平衡速度和精度)
            limit=k,  # 返回Tok-K结果
            expr=filter_expr  # 应用过滤表达式.
        )

        # 6. 构建稀疏向量检索请求: 构建稀疏向量的检索参数.
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],  # 列表格式.
            anns_field='sparse_vector',  # 检索的向量字段
            param={'metric_type': 'IP', "params": {}},  # 稀疏向量无需额外参数, 只需要指定内积相似度
            limit=k,  # 检索Tok-K结果
            expr=filter_expr  # 应用过滤表达式.
        )

        # 7. 创建加权排序器 -> 融合稠密和稀疏检索的结果, 按权重计算最终得分.
        # 权重逻辑: 稠密向量侧重语义相似度, 稀疏向量侧重关键词匹配, 可根据业务调整.
        ranker = WeightedRanker(1.0, 0.7)  # 稠密向量权重: 1.0, 稀疏向量权重: 0.7

        # 8. 执行混合检索 -> 获取稠密和稀疏向量的检索结果., 返回Top-K子块
        results = self.client.hybrid_search(
            collection_name=self.collection_name,  # 目标集合
            reqs=[dense_request, sparse_request],  # 混合检索请求列表(稠密向量, 稀疏向量)
            ranker=ranker,  # 加权排序器
            limit=k,  # 检索Tok-K结果
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]  # 返回的字段
        )[0]  # 因为就1个查询, 所以返回第0个元素.
        sub_chunks = [self._doc_from_hit(hit["entity"]) for hit in results]
        parent_docs = self._get_unique_parent_docs(sub_chunks)  # 10. 从子块中提取去重的父文档 -> 避免同一父块的多个子块重复返回.
        if len(parent_docs) < 2:
            return parent_docs[:config.CANDIDATE_M]

        if parent_docs:
            pairs = [[query, doc.page_content] for doc in parent_docs]
            scores = self.reranker.predict(pairs)  # 重排序
            ranked_parent_docs = [
                doc for _, doc in sorted(zip(scores, parent_docs), key=lambda x: x[0], reverse=True)
            ]
        else:
            ranked_parent_docs = []
        return ranked_parent_docs[:config.CANDIDATE_M]

    def _doc_from_hit(self, hit):
        # 创建并返回 Document 对象，填充内容和元数据
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )

    def _get_unique_parent_docs(self, sub_chunks):
        # 初始化集合，用于存储已处理的父块内容（去重）
        parent_contents = set()
        # 初始化列表，用于存储唯一父文档
        unique_docs = []
        # 遍历所有子块
        for chunk in sub_chunks:
            # 获取子块的父块内容，默认为子块内容
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 检查父块内容是否非空且未重复
            if parent_content and parent_content not in parent_contents:
                # 创建新的 Document 对象，包含父块内容和元数据
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # todo 元组浅拷贝
                # unique_docs.append(Document(page_content=parent_content, metadata=dict(chunk.metadata)))

                # 将父块内容添加到去重集合
                parent_contents.add(parent_content)
        # 返回去重后的父文档列表
        return unique_docs


if __name__ == '__main__':
    # 1. 实例化VectorStore对象 -> 自动连接Milvus, 创建/加载集合.
    vector_store = VectorStore()
    # 2.向量入库动作
    # 2.1 定义遍历, 记录: 文档目录.
    directory_path = '../data/android_data'
    # from document_processor import *
    #
    # # 密集向量dense -> 抓整体语义, 避免'关键词不同但是意思相近'的文本被漏掉.
    # # COLBERT -> 抓词级上下文, 解决'同词异义'的匹配问题.
    # # 稀疏向量sparse -> 抓关键词权重, 确保'特定术语'能精准命中.
    # # embedding_function.dim -> {'dense': 1024, 'colbert_vecs': 1024, 'sparse': 250002}
    # # print(f'embedding_function.dim -> {vector_store.embedding_function.dim}')
    #
    # # 2.2 获取所有的处理后的文档.
    # documents = process_documents(directory_path)       # 79个块
    # # # 2.3 添加文档到Milvus中.
    # vector_store.add_documents(documents)

    query = 'Jetpack Compose是什么'
    # query = '你认识夯哥吗?'
    results = vector_store.hybrid_search_with_reranker(query, source_filter='android')

    # 打印检索将诶过, 查看结果数量 和 具体内容.
    print(f'results: {results}')  # 结果列表: Document对象
    print(f'results数量: {len(results)}')  # 结果数量: 0 ~ 2区间
