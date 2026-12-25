# 该脚本用于: BM25搜索, 阈值: >= 0.85才会走MySQL系统.

# 导包
from rank_bm25 import BM25Okapi  # 导入 BM25 算法
import numpy as np  # 导入数值计算库
from sympy.codegen.ast import none
import os, sys
from mysql_qa.utils.preprocess import preprocess_text  # 导入文本预处理
from mysql_qa.db.mysql_client import MySQLClient  # 导入MySQL数据库操作
from mysql_qa.cache.redis_client import RedisClient  # 导入Redis缓存操作
from base import logger  # 导入日志

current_dir = os.path.dirname(os.path.abspath(__file__))
print(f'current_dir: {current_dir}')
# current_dir: D:\ai\python\project\integrated_qa_system\mysql_qa\cache

#
# D:\ai\python\Anaconda32025\envs\edu_rag\python.exe D:\ai\python\project\integrated_qa_system\mysql_qa\cache\redis_client.py


# 2. 获取当前目录的上级目录.
module_dir = os.path.dirname(current_dir)
print(f'module_dir: {module_dir}')
# module_dir: D:\ai\python\project\integrated_qa_system\mysql_qa

# 3. 获取项目根目录的绝对路径.
project_root = os.path.dirname(module_dir)
print(f'project_root: {project_root}')
# project_root: D:\ai\python\project\integrated_qa_system

# 4. 将项目根目录加入系统路径, 确保跨目录导入自定义模块(例如: config, logger)...
sys.path.insert(0, project_root)
class BM25Search:
    def __init__(self, redis_client, mysql_client):
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.logger = logger
        self.logger = logger.getChild(self.__class__.__name__)  # 自动带上类名
        # todo
        self.logger.info("带类名打印")
        self.bm25 = None
        self.questions = None
        self.original_questions = None
        self._load_data()

    def _softmax(self, scores):
        # 对输入分数进行softmax归一化, 输出总和为1的概率分布.
        # 1. 计算指数分数: 每个分数减去最大值 -> 防止数值过大导致溢出.
        exp_scores = np.exp(scores - np.max(scores))
        # 2. 返回归一化结果.
        return exp_scores / np.sum(exp_scores)

    def _load_data(self):
        # 临时变量
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"
        self.original_questions = self.redis_client.get_data(original_key)
        tokenized_questions = self.redis_client.get_data(tokenized_key)
        if not self.original_questions or not tokenized_questions:
            self.original_questions = self.mysql_client.fetch_questions()
            if not self.original_questions:
                self.logger.warning('未从MySQL加载到任何问题数据')
                return
            tokenized_questions = [preprocess_text(q[0]) for q in self.original_questions]
            self.redis_client.set_data(original_key, [q[0] for q in self.original_questions])
            self.redis_client.set_data(tokenized_key, tokenized_questions)
        self.questions = tokenized_questions
        self.bm25 = BM25Okapi(tokenized_questions)
        self.logger.info("bm25初始化成功")

    def search(self, query, threshold=0.85):
        if not query or not isinstance(query, str):
            self.logger.info("无效查询")
            return None, True
        have_answer = self.redis_client.get_data(query)
        if have_answer:
            return have_answer, False
        try:
            # 查数据库
            query_tokens = preprocess_text(query)
            scores = self.bm25.get_scores(query_tokens)
            softmax_score = self._softmax(scores)
            best_inx = softmax_score.argmax()
            best_score = softmax_score[best_inx]
            self.logger.info(f"数据库查询问题：{query} best_score：{best_score}")
            if best_score >= threshold:
                original_question = self.original_questions[best_inx]
                answer = self.mysql_client.fetch_answer(original_question)
                # - ERROR - 数据库查询异常：name 'mysql_client' is not defined
                if answer:
                    self.redis_client.set_data(f'answer:{query}', answer)
                    self.logger.info(f"搜索成功 original_question：{original_question} 相似度：{best_score}")
                    return answer, False
            self.logger.info(f'未找到可靠答案, 最高匹配度: {best_score:.3f}(低于阈值{threshold:.3f})')
            return None, True

        except Exception as e:
            self.logger.error(f"数据库查询异常：{e}")
            return None, True


# todo 2. 测试代码.
if __name__ == '__main__':
    # 1. 实例化Redis 和 MySQL客户端.
    redis_client = RedisClient()
    mysql_client = MySQLClient()

    # 2. 创建BM25搜索实例.
    bm25_search = BM25Search(redis_client, mysql_client)

    # 3. 测试搜索功能, 例如: 查询 'VMware安装VMware时显示灰色如何解决' 或者 PyCharm使用中文版本还是英文版本 或者 Python好学吗
    result = bm25_search.search(query='111为什么isalnum函数会通过中文')
    print(f'result: \n{result}')
