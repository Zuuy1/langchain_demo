import hashlib
import json
import os
import re
from operator import itemgetter
from pathlib import Path
from time import sleep

import httpx
import numpy as np
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_deepseek import ChatDeepSeek

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

model=ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_retries=2,
    extra_body={"thinking":{"type":"disabled"}}
)

documents=[
    Document(
        page_content="猫是独立的宠物，通常喜欢自己的空间。",
        metadata={"author":"张三",}
    ),
    Document(
        page_content="金鱼是初学者的流行宠物。",
        metadata={"author": "张三"},
    ),
]

class  OfflineHashEmbeddings(Embeddings):
    """Hash Embedding：**仍然是浮点数、可以跟着模型一起训练**，只是不用给每个词单独分配向量，
    用哈希函数去一张更小的共享向量池里取向量，加权组合得到最终向量"""

    # 初始化向量维度
    def __init__(self, dimensions: int = 1024):
        self.dimensions=dimensions

    def _embed(self,text:str)->list[float]:
        """把文本转成向量"""
        # 统一大小写和空白，再切分英文词、数字及中文单字。
        normalized=re.sub(r"\s+", " ", text.lower()).strip()
        tokens=re.findall(
            r"[a-z0-9]+|[\u4e00-\u9fff]",
            normalized,
        )
        # 补充相邻字符二元组，捕捉局部上下文。
        grams=[
            normalized[i:i+2]
            for i in range(len(normalized)-1)
            if not normalized[i].isspace() and not normalized[i+1].isspace()
        ]
        # 创建指定维数的零向量。
        vector=np.zeros(self.dimensions, dtype=np.float32)
        for token in tokens+grams:
            # 用哈希值决定向量位置和正负方向，并累加到对应维度。
            digest=hashlib.blake2b(
                token.encode("utf-8"),
                digest_size=8,
            ).digest()
            bucket=int.from_bytes(digest, "little")%self.dimensions
            sign=1.0 if digest[0]&1 else -1.0
            vector[bucket]+=sign
        # 做 L2 归一化，便于后续比较向量相似度。
        norm=np.linalg.norm(vector)
        if norm:
            vector/=norm
        return vector.tolist()
    # 下面两个函数意图实现文档和查询的向量化
    def embed_documents(self,texts:list[str])->list[list[float]]:
        # 将每段文档分别转换为向量。
        return [self._embed(text) for text in texts]
    def embed_query(self,text:str)->list[float]:
        # 将查询文本转换为向量。
        return self._embed(text)

# 创建向量化器实例。
embeddings=OfflineHashEmbeddings()

# 用文档和向量化器创建 Chroma 向量库并建立向量索引。
vector_store=Chroma.from_documents(
    documents,
    embeddings,
)

# results = vector_store.similarity_search_with_score("鲨鱼")
# print(results)
# sleep(2)
retriever=RunnableLambda(vector_store.similarity_search).bind(k=1)#只选取一个返回
message="使用信息来回答这个问题{question}上下文：{context}"
prompt_template=ChatPromptTemplate.from_messages([
    ('user',message)
])
def format_docs(docs):
    """把检索到的 Document 列表压成纯文本，避免 id/metadata 一起塞进 prompt。"""
    return "\n\n".join(doc.page_content for doc in docs)

# 写法二：RunnablePassthrough.assign 会把输入字典原样复制一份，再追加 context 键。
# assign 里的 itemgetter("question") 负责先从字典里取出字符串，再交给 retriever 检索。
chain=(RunnablePassthrough.assign(
        context=itemgetter("question")|retriever|format_docs)
    |prompt_template|model|StrOutputParser())
# resp=chain.invoke({"question":"猫是独立的宠物吗？"})
# print(resp)
# sleep(6)


# result =chain.invoke({"question":"北京今天天气怎么样？"})
# print(result)
# sleep(6)

#用@tool把 HTTP 请求包装成 LangChain 工具
@tool
def deepseek_search(query:str,count:int=5)->str:
    "使用deepseek官方search api搜索网页实时返回信息"
    api_key=os.environ.get("DEEPSEEK_API_KEY")

    response=httpx.post(
        "https://api.deepseek.com/v1/tools/search",
        headers={
            "Authorization":f"Bearer {api_key}",
            "Content-Type":"application/json",
        },
        json={
            "query":query,
            "count":count,
            "need_content":False,
        },
        timeout=60,
    )
    response.raise_for_status()
    return json.dumps(
        response.json().get("results", []),
        ensure_ascii=False,
)
search=deepseek_search
result=search.invoke({
    "query":"北京的天气",
    "count":3,
})

tools = [deepseek_search]

agent = create_agent(
    model=model,
    tools=tools,
)

resp=agent.invoke({
    "messages":[{"role":"user","content":"中国的首都在哪里"}]
})
print(resp["messages"][-1].content)

resp2 = agent.invoke(
{"messages": [("user", "北京的天气怎么样")]}
)
print(resp2["messages"][2].content)
sleep(6)