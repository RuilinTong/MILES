# -*-coding:utf8-*-

from memory import memory_functions
from generator import embedding as llm_embed


def split_step_embeddings(ori_step, split_pos, ori_embeddings, embedding_model, token_model, embed_params, api_key):
    """
    split text in one node and corresponding embeddings.
    :return:
    """
    if split_pos == 0:
        return []
    if split_pos == len(ori_step):
        return ori_embeddings
    ori_chunks = memory_functions.split_chunk_by_punctuation(
        text=ori_step, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
        overlap=embed_params['overlap'], model_name=token_model
    )
    new_step = ori_step[:split_pos]
    new_chunks = memory_functions.split_chunk_by_punctuation(
        text=new_step, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
        overlap=embed_params['overlap'], model_name=token_model
    )
    change_chunks = []
    new_embeddings = []
    for i in range(len(new_chunks)):
        if ori_chunks[i] != new_chunks[i]:
            change_chunks.append(new_chunks[i])
        else:
            new_embeddings.append(ori_embeddings[i])
    for ci in change_chunks:
        embed = llm_embed.llm_embedding(texts=ci, model=embedding_model, api_key=api_key)
        new_embeddings.append(embed)
    return new_embeddings
