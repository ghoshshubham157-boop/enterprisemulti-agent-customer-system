from functools import lru_cache
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

@lru_cache(maxsize=1)
def chat_model():
    return ChatOllama(
        model="qwen3:4b",
        temperature=0
    )

def respond(system, question):
    output = chat_model().invoke([SystemMessage(content=system), HumanMessage(content=question)]).content
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return ' '.join(x.get('text', '') for x in output if isinstance(x, dict)).strip()
    return str(output)