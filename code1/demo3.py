import os
from pathlib import Path
from time import sleep

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

model=ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    temperature=0,
    max_retries=2,
    extra_body={"thinking":{"type":"disabled"}}
)

parser=StrOutputParser() 

agent = create_agent(
    model=model,
    tools=[],
    system_prompt="你是一个乐于助人的助手，请用中文回答。",
    checkpointer=InMemorySaver(),
)

config={"configurable":{"thread_id":"张三123"}}
# 其中 thread_id 用来标识一次对话线程。agent 配置了 InMemorySaver()，调用 agent
# 时把 config 传进去，LangGraph 就能按这个线程保存和恢复对话状态。
# resp1=agent.invoke(
#     {"messages":[{"role":"user","content":"我今天吃了三文鱼，你呢？"}]},
#     config,
# )
# print(resp1["messages"][-1].content)#打印最后一条消息的内容

# resp2 = agent.invoke(
#     {"messages": [{"role": "user", "content": "我今天吃了什么？"}]},
#     config,
# )
# print(resp2["messages"][-1].content)

# 提示模板里补上历史消息占位符：variable_name 要与存放历史消息的键保持一致
MessagesPlaceholder(variable_name="messages")

stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "我是老大"}]},
    config,
    version="v3",
)

for message in stream.messages:
    for token in message.text:
        print(token, end="", flush=True)
        sleep(0.02)  # 模拟流式输出的延迟
final_state = stream.output
#循环是为了边生成边显示，final_state 是为了拿到运行完成后的最终状态。
stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "我是谁？"}]},
    config,
    version="v3",
)

for message in stream.messages:
    for token in message.text:
        print(token, end="", flush=True)
        sleep(0.02)  # 模拟流式输出的延迟
final_state = stream.output
