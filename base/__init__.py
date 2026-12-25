# 导包
import os
import sys

#print(sys.path)
# os.path.dirname() 的作用是：返回路径中“目录部分”，去掉最后一段（文件名或最后一级目录）。
module_dir = os.path.dirname(os.path.abspath(__file__))
#print(module_dir)
project_root = os.path.dirname(module_dir)
#print(project_root)

if module_dir not in sys.path:
    sys.path.insert(0, module_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)
#print(sys.path)
#
# D:\ai\python\Anaconda32025\envs\edu_rag\python.exe
# D:\ai\python\project\my_qa_system\base\__init__.py

# ['D:\\ai\\python\\project\\my_qa_system\\base', 'D:\\ai\\python\\project\\my_qa_system',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\python311.zip', 'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\DLLs',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\Lib', 'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\Lib\\site-packages']
# D:\ai\python\project\my_qa_system\base


# D:\ai\python\project\my_qa_system
# ['D:\\ai\\python\\project\\my_qa_system\\base', 'D:\\ai\\python\\project\\my_qa_system',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\python311.zip', 'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\DLLs',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\Lib', 'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag',
#  'D:\\ai\\python\\Anaconda32025\\envs\\edu_rag\\Lib\\site-packages']

from config import config
from logger import logger
