from functools import lru_cache

from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import settings
from app.services.aws_client import openrouter_api_key


@lru_cache(maxsize=1)
def chat_model():
    return ChatOpenRouter(
        model=settings.openrouter_model,
        api_key=openrouter_api_key(),
        temperature=0
    )


def respond(system, question):
    output = chat_model().invoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=question)
        ]
    ).content

    if isinstance(output, str):
        return output

    if isinstance(output, list):
        return ' '.join(
            x.get('text', '')
            for x in output
            if isinstance(x, dict)
        ).strip()

    return str(output)