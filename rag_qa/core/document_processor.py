# 该脚本用于: 处理输入文档, 分块并准备向量存储.

# 导包
import os  # 文件操作
from langchain_community.document_loaders import TextLoader  # 加载纯文本文件(.txt)用的工具
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader  # 加载(.md)文件的工具, 保留标题,列表等结构化信息
from langchain_text_splitters import MarkdownTextSplitter  # 针对 .md文档的文本分割器.
from datetime import datetime  # 用于记录文档加载/处理时间.
from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter  # 适配中文教育文本层级结构
from rag_qa.edu_text_spliter import AliTextSplitter  # 阿里中文优化(教育场景专用文本分割器)
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, \
    OCRIMGLoader  # 教育场景专用文档加载器(支持OCR, 处理扫描版课件, 图片文字等.)
from base.logger import logger  # 日志类
from base.config import config  # 日志类 as config
import sys, os

current_dir = os.path.dirname(os.path.abspath(__file__))
# . 定义支持的文件类型及其对应的加载器字典
module_dir = os.path.dirname(current_dir)
print(f'module_dir: {module_dir}')
# module_dir: D:\ai\python\project\integrated_qa_system\mysql_qa

# 3. 获取项目根目录的绝对路径.
project_root = os.path.dirname(module_dir)
print(f'project_root: {project_root}')
# project_root: D:\ai\python\project\integrated_qa_system

# 4. 将项目根目录加入系统路径, 确保跨目录导入自定义模块(例如: config, logger)...
sys.path.insert(0, project_root)

document_loaders = {
    # 文本文件使用 TextLoader
    ".txt": TextLoader,
    # PDF 文件使用 OCRPDFLoader
    ".pdf": OCRPDFLoader,
    # Word 文件使用 OCRDOCLoader
    ".docx": OCRDOCLoader,
    # PPT 文件使用 OCRPPTLoader
    ".ppt": OCRPPTLoader,
    # PPTX 文件使用 OCRPPTLoader
    ".pptx": OCRPPTLoader,
    # JPG 文件使用 OCRIMGLoader
    ".jpg": OCRIMGLoader,
    # PNG 文件使用 OCRIMGLoader
    ".png": OCRIMGLoader,
    # Markdown 文件使用 UnstructuredMarkdownLoader
    ".md": UnstructuredMarkdownLoader
}


# 根据路径 返回  list[Document]
def load_documents_from_directory(directory_path):
    documents = []
    # basename  从完整路径中提取最后一部分（通常是文件名或目录名）。
    source = os.path.basename(directory_path).replace('_data', "")
    # os.walk()返回 当前目录路径, 子目录列表, 文件列表.
    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)
            # 提取文件扩展名并转为小写 -> 统一格式.
            file_extension = os.path.splitext(file)[1].lower()
            if file_extension in document_loaders:
                try:
                    loader_class = document_loaders[file_extension]
                    if file_extension == '.txt':
                        loader = loader_class(file_path, encoding="utf-8")
                    else:
                        loader = loader_class(file_path)
                    loaded_docs = loader.load()  # -> list[Document]
                    for doc in loaded_docs:
                        # 为文档添加学科类别元数据, 例如: ai
                        doc.metadata["source"] = source
                        # 为文档添加文件路径元数据
                        doc.metadata["file_path"] = file_path
                        # 为文档添加当前时间戳元数据, 精确到秒
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                        #正确写法（展开合并）   append（导致嵌套 list）
                    documents.extend(loaded_docs)
                    logger.info(f'成功加载文件: {file_path}')
                except Exception as e:
                    logger.error(f'加载文件 {file_path} 失败: {str(e)}')
                    return []
    return documents


# 切分一个文档返回
def process_documents(directory_path,
                      parent_chunk_size=config.PARENT_CHUNK_SIZE,
                      child_chunk_size=config.CHILD_CHUNK_SIZE,
                      chunk_overlap=config.CHUNK_OVERLAP):
    documents = load_documents_from_directory(directory_path)  # list[Document]
    logger.info(f"加载的文档数量: {len(documents)}")
    # 2.  分词器（通用）
    parent_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    child_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)
    #   Markdown 专用分词器
    markdown_parent_splitter = MarkdownTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    markdown_child_splitter = MarkdownTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    child_chunks = []
    for i, doc in enumerate(documents):  # doc 类型是 Document
        #  splitext -> root, ext
        print('file_path    '   ,  doc.metadata.get("file_path", ""))
        file_extension = os.path.splitext(doc.metadata.get("file_path", ""))[1].lower()
        is_md = (file_extension == '.md')

        parent_splitter_to_use = markdown_parent_splitter if is_md else parent_splitter
        child_splitter_to_use = markdown_child_splitter if is_md else child_splitter

        logger.info(f'处理文档: {doc.metadata["file_path"]}, 使用切分器: {"Markdown" if is_md else "ChineseRecursive"}')
        parent_docs = parent_splitter_to_use.split_documents([doc])
        for j, parent_doc in enumerate(parent_docs):
            parent_id = f"doc_{i}_parent_{j}"
            logger.info(f'处理文档parent_id: {parent_id}')
            parent_doc.metadata["parent_id"] = parent_id
            sub_chunks = child_splitter_to_use.split_documents([parent_doc])
            for k, sub_chunk in enumerate(sub_chunks):
                sub_chunk.metadata["parent_id"] = parent_id
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                sub_chunk.metadata["id"] = f'{parent_id}_child_{k}'
                child_chunks.append(sub_chunk)
    logger.info(f"切分完成的子块总数: {len(child_chunks)}")
    return child_chunks


if __name__ == '__main__':
    print("asdfsadf", config.PARENT_CHUNK_SIZE)
    # # 1. 定义测试目录路径 -> 目标文件夹, 含待加载的各类文件.
    # directory_path = '../data/ai_data'
    # # 2. 调用核心加载函数 -> 加载目录下所有的支持类型文件.
    # documents = load_documents_from_directory(directory_path)
    # # 3. 打印结果 -> 生产环境下, 需要注释.
    # print(f'加载完成的文档总数: {len(documents)}')
    # print(f'前1个文档详情: {documents[0] if documents else "未加载到任何文档"}')

    # 4. 调用文档处理函数 -> 加载指定目录并切分文档.

    chunks = process_documents('../data/android_data', config.PARENT_CHUNK_SIZE, config.CHILD_CHUNK_SIZE,
                               config.CHUNK_OVERLAP)
    print(f'切分完成的子块总数: {len(chunks)}')
    print(f'前1个子块详情: {chunks[0] if chunks else "未切分到任何子块"}')
