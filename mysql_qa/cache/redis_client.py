import redis
import json
import os, sys

from modelscope.models.cv.ocr_detection.modules.layers import set_layer_from_config

# todo 0.路径相关 -> 如下的设置是为了 <<将项目根目录加入系统路径>>, 绝大多数电脑不设置也可以, 如果你直接导包遇到问题了, 请执行如下设置.
# # 1.获取当前文件所在目录的绝对路径.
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
from base import config, logger


class RedisClient:
    def __init__(self):
        self.config = config
        self.logger = logger
        try:
            self.client = redis.StrictRedis(
                host=self.config.REDIS_HOST,
                port=self.config.REDIS_PORT,
                db=self.config.REDIS_DB,
                password=self.config.REDIS_PASSWORD,
                decode_responses=True
            )
        except redis.RedisError as e:
            self.logger.error(f'Redis连接异常: {e}')
            raise  # 声明抛出异常.

        self.logger.info('Redis连接成功')

    def set_data(self, key, value):
        try:  # ensure_ascii: 保证中文等非ASCII字符正常显式.
            self.client.set(key, json.dumps(value, ensure_ascii=False))
            self.logger.info(f'Redis存储数据成功: {key}')
        except redis.RedisError as e:
            self.logger.error(f'Redis存储数据失败: {e}')

    def get_data(self, key):
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except redis.RedisError as e:
            self.logger.error(f'Redis获取数据失败: {e}')
            return None  # 保持方法的返回值一致性.

    def del_data(self, key):
        try:
            deleted = self.client.delete(key)
            return deleted > 0   # True 表示删除了，False 表示 key 不存在
        except redis.RedisError as e:
            self.logger.error(f'Redis删除key : {e}')
            return False  # 保持方法的返回值一致性.

    def get_answer(self, query):
        try:
            answer = self.client.get(f"answer:{query}")
            if answer:
                self.logger.info(f'从Redis中获取答案成功: {query}')
                return answer
            # 3.走到这里, 说明缓存答案不存在, 需要从数据库中查询, 返回None
            return None
        except redis.RedisError as e:
            self.logger.error(f'从Redis中获取答案失败: {e}')
            return None









if __name__ == '__main__':
    redis_client = RedisClient()
    print("所有的 key   ",redis_client.client.keys("*"))
    # print("qa_tokenized_questions del_data    ",redis_client.del_data('qa_original_questions'))
    # print("所有的 key   ", redis_client.client.keys("*"))