# 该脚本用于: MySQL数据库的基础操作.
import configparser

# 导入MySQL操作和数据处理依赖库.
import pymysql  # 用于构建MySQL数据库连接
import pandas as pd  # 用于数据处理
import sys, os  # sys用于管理系统路径, os用于处理文件刘静.

# todo 1.路径配置.
# 1. 获取当前文件所在目录的绝对路径, 即: 当前脚本所在的文件夹.
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir: {current_dir}')    # D:\workspace\ai_30_bj\integrated_qa_system\mysql_qa\db

# 2.获取当前目录的上一级目录.
module_dir = os.path.dirname(current_dir)
# print(f'module_dir: {module_dir}')      # D:\workspace\ai_30_bj\integrated_qa_system\mysql_qa

# 3. 获取项目的根目录.
project_root = os.path.dirname(module_dir)
# print(f'project_root: {project_root}')  # D:\workspace\ai_30_bj\integrated_qa_system

# 4. 将项目根目录加入系统路径, 确保跨目录导入自定义模块(例如: config, logger)...
sys.path.insert(0, project_root)

# 5. 导入自定义模块: 配置文件管理模块.

from base import config, logger


class MySQLClient():
    def __init__(self):
        self.config = config
        self.logger = logger
        logger.info(f'mysql 过滤日志级别 : {str(logger.getEffectiveLevel())}')
        try:
            self.connection = pymysql.connect(
                host=config.MYSQL_HOST,  # MySQL服务器主机地址
                user=config.MYSQL_USER,  # MySQL登录用户名
                password=config.MYSQL_PASSWORD,  # MySQL登录密码
                database=config.MYSQL_DATABASE  # 数据库名称

            )
            self.cursor = self.connection.cursor()
            self.logger.info("mysql 连接成功")
        except pymysql.MySQLError as e:
            self.logger.error(f'MySQL 连接失败: {e}')
            raise  # 抛出异常, 不屏蔽错误, 让调用方感知连接失败.

    def create_table(self):
        create_table_query = """
        CREATE TABLE IF NOT EXISTS jpkb (
            id INT AUTO_INCREMENT PRIMARY KEY,      # 自增主键
            subject_name VARCHAR(20),               # 学科名称
            question VARCHAR(1000),                 # 问题内容
            answer VARCHAR(1000))                   # 答案内容
        """
        try:
            self.cursor.execute(create_table_query)
            self.connection.commit()
            self.logger.info("表创建成功")
        except pymysql.MySQLError as e:
            self.logger.error(f'创建表失败: {e}')
            raise

    def insert_data(self, csv_path):
        try:
            data_df = pd.read_csv(csv_path)
            for index, row in data_df.iterrows():
                insert_query = "insert into jpkb(subject_name, question, answer) values(%s, %s, %s)"
                self.cursor.execute(insert_query, (row['学科名称'], row['问题'], row['答案']))
            self.connection.commit()
            self.logger.info("mysql 数据插入成功")
        except MemoryError as e:
            self.logger.error(f'数据插入失败: {e}')
            # 5.2 事务回滚: 把数据库连接恢复到事务开始前的状态 -> 类似于: Linux的快照.
            self.connection.rollback()
            # 5.3 抛出异常, 不屏蔽错误, 让调用方感知数据插入失败.
            raise

    def fetch_questions(self):
        try:
            self.cursor.execute("select question from jpkb")
            result = self.cursor.fetchall()
            self.logger.info("数据查询成功")
            # (('用上下文管理器实现函数运行时间的计算?',), ("有字典{'a':1,'b':2,'c':3},现在有一个需求\n装饰器练习题",),
            return result
        except pymysql.MySQLError as e:
            self.logger.error(f'数据查询失败: {e}')
            return []

    def fetch_answer(self, question):
        try:
            self.cursor.execute("select answer from jpkb where question=%s", (question,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except pymysql.MySQLError as e:
            self.logger.error(f'答案获取失败: {e}')
            # 6. 返回空字符串, 避免异常.
            return None

    def close(self):
        try:
            self.connection.close()
        except pymysql.MySQLError as e:
            self.logger.error(f"关闭连接失败: {e}")


if __name__ == '__main__':
    config = MySQLClient()
    print(config.fetch_questions())
