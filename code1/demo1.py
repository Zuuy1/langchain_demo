import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage

#可以传不同的角色,角色分为三种：系统、用户、AI。
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

model=ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_retries=2,
    extra_body={"thinking":{"type":"disabled"}}
)

messages = [
SystemMessage(content="请将以下内容翻译成意大利语"),#给出任务设定
HumanMessage(content="你吃了吗")#是普通用户说的话
]

result=model.invoke(messages)
#print(result.content)
#invoke喂输入拿结果，同步调用，阻塞等待，一次性返回完整结果。
#stream流式输出，一个字一个字吐。
#batch(input1,input2)批量跑多个输入，并发执行多条。

parser=StrOutputParser()  #空构造函数直接创建
result_str=parser.invoke(result)
#print(result_str)

chain=model|parser  #管道符号，链式调用，前一个的输出作为后一个的输入
print(chain.invoke(messages))
