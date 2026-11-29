import os
from pathlib import Path
from time import sleep

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

model=ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_retries=2,
    extra_body={"thinking":{"type":"disabled"}}
)
#定义提示模板
MessagesPlaceholder(variable_name="messages")
prompt_template=ChatPromptTemplate.from_messages([
    ("system","请将以下内容翻译成{language}"),
    # 提示模板里补上历史消息占位符：variable_name 要与存放历史消息的键保持一致
    MessagesPlaceholder("messages"),
    ("user","{text}")#"human","user"是同义词，都是用户角色
])
#from_messages接收一个消息数组,元组里一个角色对应一句话
parser=StrOutputParser() 

chain=prompt_template|model|parser
# 用字典的方式来进行传参
print(
    chain.invoke({"language": "意大利语", "text": "你吃了吗", "messages": []})
)
sleep(10)
# app=FastAPI(
#     title="我的LangChain1.5.2服务",
#     version="1.0.0",
#     description="这是一个基于LangChain1.5.2的翻译服务示例"
# )#创建一个FastAPI应用实例

# class TranslationRequest(BaseModel):
#     language: str
#     text: str

# @app.post("/translate")
# def translate(request: TranslationRequest):
#     response=chain.invoke({
#         "language": request.language,
#         "text": request.text
#     })
#     return {"output":response}
