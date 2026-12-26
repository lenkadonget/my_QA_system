import sys, os  # 导入路径处理和系统配置.
import time  # 导入 time 模块，用于计算时间

from rag_qa.core.pompts import RAGPrompts  # 导入RAG相关的提示模板 -> 定义大模型的输入和输出格式.
from rag_qa.core.query_classifier import QueryClassifier  # 导入查询分类器 -> 判断用户问题属于通用知识还是专业咨询,意图识别
from rag_qa.core.strategy_selector import StrategySelector  # 导入策略选择器 -> 专业咨询的情况下用哪种检索策略(例如:直接检索...)
from rag_qa.core.vector_store import VectorStore

current_dir = os.path.dirname(os.path.abspath(__file__))  # D:\workspace\ai_30_bj\integrated_qa_system\rag_qa\core
# 2. 获取当前目录的上级目录.
rag_qa_path = os.path.dirname(current_dir)  # D:\workspace\ai_30_bj\integrated_qa_system\rag_qa
# 3. 将rag_qa目录添加到Python的模块搜索路径.
sys.path.insert(0, rag_qa_path)
# 4. 获取项目根目录.
project_root = os.path.dirname(rag_qa_path)  # D:\workspace\ai_30_bj\integrated_qa_system
# 5. 将项目根目录添加到Python的模块搜索路径.
sys.path.insert(0, project_root)
from base.logger import logger
from base.config import config


class RAGSystem:
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.rag_prompt = RAGPrompts.rag_prompt()
        classifier_path = os.path.join(rag_qa_path, 'models', 'bert_query_classifier')  # 加载分词器
        self.query_classifier = QueryClassifier(classifier_path)
        self.strategy_selector = StrategySelector()  # 初始化策略选择器

    # 专业模式下走
    def _retrieve_with_hyde(self, query, source_filter=None):
        """
        函数作用: 针对于抽象/开放性查询, 先生成假设性答案, 再用假设答案检索文档 -> 解决 抽象查询 直接检索关键词 匹配度低 的问题.
        :param query: 用户的原始查询文本(str).
        :param source_filter: 检索来源过滤条件(str或者None), 例如: education表示只检索与教育相关的文档,  None表示不过滤.
        :return: list[Document], 每个Document对象的page_content属性为文档文本, 用于后续生成答案的上下文.
        """
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        #  1.获取假设问题生成的 Prompt 模板
        hyde_prompt_template = RAGPrompts.hyde_prompt()  # 使用 template 后缀区分
        #  2.调用大语言模型生成假设答案
        try:
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer}'")
            # 3.使用假设答案进行检索，并返回检索结果
            #  注意：HyDE 通常只用于生成检索向量，不一定需要 rerank 这一步，但这里复用了
            return self.vector_store.hybrid_search_with_reranker(
                hypo_answer,  # 检索关键词: 生成的假设答案.
                k=config.RETRIEVAL_K,  # 使用 K 而非 M
                source_filter=source_filter  # 应用来源过滤条件.
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

        # todo 3.3 定义私有方法，使用子查询进行检索 -> 将复杂查询拆分为子查询, 分别检索后合并结果.

    def _retrieve_with_subqueries(self, query, source_filter=None):
        """
        函数作用: 针对于多实体/多方面的复杂查询, 拆分为多个简单子查询, 分别检索后合并去重 -> 解决多维度查询检索不全面的问题.
        :param query: 用户的原始查询文本.
        :param source_filter: 检索来源过滤条件(str或者None), 例如: education表示只检索与教育相关的文档,  None表示不过滤.
        :return: list[Document]对象.
        """
        logger.info(f"使用子查询策略进行检索 (查询: '{query}')")
        #   获取子查询生成的 Prompt 模板
        subquery_prompt_template = RAGPrompts.subquery_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成子查询列表
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询: {subqueries}")
            if not subqueries:
                logger.warning("未能生成有效的子查询")
                return []

            #  初始化空列表，用于存储所有子查询的检索结果
            all_docs = []
            #   遍历每个子查询
            for sub_q in subqueries:
                #   使用子查询进行检索，并将结果添加到列表中
                #   这里对每个子查询都执行了 hybrid search + rerank，开销可能较大
                docs = self.vector_store.hybrid_search_with_reranker(
                    sub_q, k=config.RETRIEVAL_K, source_filter=source_filter  # 应用来源过滤条件  # 使用 K
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个文档")

            #   对所有检索结果进行去重 (基于对象内存地址，如果 Document 内容相同但对象不同则无法去重)
            #   更可靠的去重方式是基于文档内容或 ID
            unique_docs_dict = {doc.page_content: doc for doc in all_docs}  # 基于内容去重
            unique_docs = list(unique_docs_dict.values())

            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            #   返回去重后的文档，限制数量 (是否需要在此处限制? retrieve_and_merge 末尾会限制)
            # return unique_docs[: configig.CANDIDATE_M]
            return unique_docs  # 返回所有唯一文档，让 retrieve_and_merge 处理数量

        except Exception as e:
            logger.error(f"子查询策略执行失败: {e}")
            return []

        #  todo 3.4 定义私有方法，使用回溯问题进行检索 -> 将复杂查询简化为基础问题后再检索.

    def _retrieve_with_backtracking(self, query, source_filter=None):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        #   获取回溯问题生成的 Prompt 模板
        backtrack_prompt_template = RAGPrompts.backtracking_prompt()  # 使用 template 后缀区分
        try:
            #   调用大语言模型生成回溯问题
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            #   使用回溯问题进行检索，并返回检索结果
            return self.vector_store.hybrid_search_with_reranker(
                simplified_query, k=config.RETRIEVAL_K, source_filter=source_filter  # 使用 K
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

        # todo 3.5 核心方法: 根据检索策略检索文档, 用 合并/筛选最终上下文对象.

    # 专业模式下走
    def retrieve_and_merge(self, query, source_filter=None, strategy=None):  # 新增 strategy 参数
        """
        函数作用: 统一入口: 根据指定策略(或自动选择策略)调用对应检索方法, 筛选最终用于生成答案的上下文文档.
        :param query: 用户的原始查询文本 -> str, 传递给策略选择器 和 检索方法.
        :param source_filter: 检索来源过滤条件
        :param strategy: 指定检索策略, 可选: 直接检索, 回溯问题检索...
        :return: list[Document]
        """
        # 1. 如果未指定检索策略，自动选择检索策略.
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)

        # 2. 根据策略调用对应的检索方法. -> 获取候选文档列表.
        ranked_sub_chunks = []  # 初始化
        if strategy == "回溯问题检索":
            ranked_sub_chunks = self._retrieve_with_backtracking(query)
        elif strategy == "子查询检索":
            ranked_sub_chunks = self._retrieve_with_subqueries(query)  # 返回的是唯一文档列表   文档文档文档文档文档——----------------
            # 注意：子查询返回的是已 rerank 过的父文档或子块列表，后续合并逻辑可能需要调整
            # 当前实现中，子查询返回的是初步检索（可能已rerank）的块，再进行合并
        elif strategy == "假设问题检索":
            ranked_sub_chunks = self._retrieve_with_hyde(query)
        else:  # 默认或“直接检索”
            logger.info(f"使用直接检索策略 (查询: '{query}')")
            ranked_sub_chunks = self.vector_store.hybrid_search_with_reranker(
                query, k=config.RETRIEVAL_K, source_filter=source_filter
            )  # 注意 hybrid_search_with_reranker 返回的是 rerank 后的父文档

        # 3. 选择最终上下文文档, 截取前config.CANDIDATE_M个文档(控制上下文长度, 避免LLM输入超限)
        logger.info(f"策略 {strategy} 检索到 {len(ranked_sub_chunks)} 个候选文档")
        final_context_docs = ranked_sub_chunks[: config.CANDIDATE_M]  # 截取前 config.CANDIDATE_M 个文档
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")

        # 4. 返回最终的上下文文档
        return final_context_docs

    def generate_answer(self, query, source_filter=None):
        start_time = time.time()
        logger.info(f"开始处理查询: {query}, 学科过滤: {source_filter}")
        query_category = self.query_classifier.predict_category(query)
        if query_category == "通用知识":
            logger.info("查询为通用知识, 直接调用LLM生成答案")

            # 3.1 构造LLM提示: 通用知识无需上下文, 仅传入: 问题 和 客服电话.
            prompt_input = self.rag_prompt.format(
                context="",  # 通用知识无上下文
                question=query,  # 用户录入的要查询的问题
                phone=config.CUSTOMER_SERVICE_PHONE  # 配置中的客服电话
            )

            try:
                # 3.2 调用LLM生成答案.
                answer = self.llm(prompt_input)
            except Exception as e:
                # 3.3 处理异常: LLM调用失败是, 返回包含客服电话的错误提示.
                logger.error(f'直接调用LLM失败: {e}')
                answer = f"抱歉,处理您的通用知识问题时出错,请联系人工客服: {config.CUSTOMER_SERVICE_PHONE}"

            # 3.4 记录通用知识查询的处理结果 -> 耗时, 查询内容.
            processing_time = time.time() - start_time
            logger.info(f"通用知识查询处理完成, 耗时: {processing_time:.3f}s, 查询问题: {query}")
            return answer
        logger.info("查询为专业咨询, 执行完整 RAG 流程")
        strategy = self.strategy_selector.select_strategy(query)  # 直接调用大模型
        context_docs = self.retrieve_and_merge(query, source_filter=source_filter, strategy=strategy)
        if context_docs:
            # 走这里, 说明检索到了文档, 拼接即可.
            context = "\n\n".join([doc.page_content for doc in context_docs])
            logger.info(f"构建上下文完成, 包含 {len(context_docs)} 个文档块")
        else:
            # 走这里, 说明没有检索到文档, 设置上下文为空即可.
            context = ""
            logger.info("未检索到相关文档, 上下文为空")

        # 4.4 构建LLM提示: 拼接: 上下文文本, 问题, 客服电话.
        prompt_input = self.rag_prompt.format(
            context=context,
            question=query,
            phone=config.CUSTOMER_SERVICE_PHONE
        )

        try:
            # 4.5 调用LLM生成答案.
            answer = self.llm(prompt_input)
        except Exception as e:
            # 4.6 处理异常: LLM调用失败是, 返回包含客服电话的错误提示.
            logger.error(f'直接调用LLM失败: {e}')
            answer = f"抱歉,处理您的 专业咨询 问题时出错,请联系人工客服: {config.CUSTOMER_SERVICE_PHONE}"

        # 4.7 记录 专业咨询 查询的处理结果 -> 耗时, 查询内容.
        processing_time = time.time() - start_time
        logger.info(f"查询处理完成, 耗时: {processing_time:.3f}s, 查询问题: {query}")

        # 4.8 返回最终的答案.
        return answer


# todo 4.测试代码.
if __name__ == '__main__':
    # 1. 实例化向量数据库.
    vector_store = VectorStore()
    # 2. 定义大语言模型调用函数.
    llm = StrategySelector().call_dashscope

    # 3. 创建RAGSystem核心类的实例 -> 传入: 向量数据库实例, 大语言模型调用函数.
    rag_system = RAGSystem(vector_store, llm)

    # 4. 测试生成答案: 查询'AI学科的课程大纲内容有什么', 过滤条件'ai' -> 只检索AI相关文档.      query = 'Jetpack Compose是什么'
    answer = rag_system.generate_answer('android培训结束后学到心竞争力有哪些', source_filter='android')
    # answer = rag_system.generate_answer('AI学科的课程大纲内容有什么', source_filter='bigdata')
    # answer = rag_system.generate_answer('你认识夯哥吗?', source_filter='bigdata')
    # answer = rag_system.generate_answer('计算圆周率近似值的方法有哪些？', source_filter='ai')
    # # 5. 打印模型生成的答案 -> 实际部署时可改为: 返回给前端或者存储.
    print(answer)
