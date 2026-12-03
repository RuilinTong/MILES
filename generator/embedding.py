# -*-coding:utf8-*-

import os
import numpy as np
from openai import AsyncOpenAI
from litellm import embedding


def openai_embedding(
    texts: list[str],
    model: str = "text-embedding-3-small",
    base_url: str = None,
    api_key: str = None,
) -> np.ndarray:
    if not api_key:
        api_key = os.environ["OPENAI_API_KEY"]

    openai_async_client = (
        AsyncOpenAI() if base_url is None else AsyncOpenAI(base_url=base_url)
    )
    response = openai_async_client.embeddings.create(
        model=model, input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])


def llm_embedding(texts, model='text-embedding-3-small', api_key=''):
    if not isinstance(texts, list):
        in_texts = [texts]
    else:
        in_texts = texts
    response = embedding(model=model, input=in_texts, api_key=api_key, encoding_format="float")
    return np.squeeze(np.array([dp['embedding'] for dp in response.data]))
