# -*-coding:utf8-*-

import copy
import pickle
import tiktoken
import numpy as np
from litellm import embedding

from memory import memory_functions
from generator import embedding as llm_embed


def get_state_chunks(solution_trace, embedding_model, token_model, embed_params, api_key, action_id, txt2embed_file):
    """
    get reasoning state chunks of question and current response.
    :return:
    """
    reasoning_state = []
    for i in sorted(solution_trace.keys()):
        reasoning_state.append(solution_trace[i])
    # previous state.
    previous_state = '\n\n'.join(reasoning_state[:-1])
    # new state.
    cur_step = reasoning_state[-1]
    current_state = copy.deepcopy(previous_state) + '\n\n' + cur_step
    # convert to overlapped text chunks.
    if len(solution_trace) > 1:
        prv_chunks = memory_functions.split_chunk_by_punctuation(
            text=previous_state, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
            overlap=embed_params['overlap'], model_name=token_model
        )
    else:
        prv_chunks = []
    cur_chunks = memory_functions.split_chunk_by_punctuation(
        text=current_state, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
        overlap=embed_params['overlap'], model_name=token_model
    )
    if txt2embed_file is not None:
        with open(txt2embed_file, 'rb') as fr:
            txt2embed = pickle.load(fr)
    else:
        txt2embed = {}
    new_embed, rm_chunk, chunk2embed = get_new_embeddings(
        prv_chunks=prv_chunks, cur_chunks=cur_chunks, embedding_model=embedding_model,
        token_model=token_model, api_key=api_key, txt2embed=txt2embed
    )
    # consider multiple actions.
    chunk2embed.update(txt2embed)
    start2chunk = get_action_chunks(
        previous_state=previous_state, cur_step=cur_step, action_id=action_id,
        embed_params=embed_params, token_model=token_model, full_cur_chunks=cur_chunks,
        embedding_model=embedding_model, api_key=api_key, txt2embed=chunk2embed
    )
    return new_embed, rm_chunk, start2chunk


def get_action_chunks(previous_state, cur_step, action_id, embed_params, token_model, full_cur_chunks,
                      embedding_model, api_key, txt2embed):
    start2chunk = {}
    if action_id is None:
        return start2chunk
    for di in action_id:
        aid, pos = di
        start, end = pos
        start2chunk[start] = []  # start embedding position, replace embedding.
    for si in start2chunk.keys():
        new_state = previous_state + '\n\n' + cur_step[:si]
        new_chunks = memory_functions.split_chunk_by_punctuation(
            text=new_state, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
            overlap=embed_params['overlap'], model_name=token_model
        )
        start_pos = len(new_chunks)
        for i, ci in enumerate(new_chunks):
            if ci != full_cur_chunks[i]:
                start_pos = i
                break
        replace_embed = []
        for j in range(start_pos, len(new_chunks)):
            if new_chunks[j] in txt2embed:
                embed = txt2embed[new_chunks[j]]
            else:
                embed = llm_embed.llm_embedding(texts=new_chunks[j], model=embedding_model, api_key=api_key)
            replace_embed.append(embed)
        start2chunk[si] = [start_pos, replace_embed]
    return start2chunk


def get_new_embeddings(prv_chunks, cur_chunks, embedding_model, token_model, api_key, txt2embed):
    # identify new chunks from current chunks
    remove_chunks = []
    for i in range(len(prv_chunks)):
        if prv_chunks[i] != cur_chunks[i]:
            remove_chunks.append(i)
    remove_prv_chunk = len(remove_chunks)
    # compute embeddings of new chunks.
    if len(remove_chunks) > 0:
        start = remove_chunks[0]
    else:
        start = len(prv_chunks)
    all_chunks = []
    for i in range(start, len(cur_chunks)):
        if cur_chunks[i] not in txt2embed:
            all_chunks.append(cur_chunks[i])
    # batch embedding computation.
    if len(all_chunks) > 0:
        chunk2embed = get_text2embed(
            all_chunks=all_chunks, embedding_model=embedding_model, token_model=token_model, api_key=api_key)
    else:
        chunk2embed = {}
    new_embeddings = []
    for i in range(start, len(cur_chunks)):
        if cur_chunks[i] in txt2embed:
            emebed = txt2embed[cur_chunks[i]]
        else:
            emebed = chunk2embed[cur_chunks[i]]
        new_embeddings.append(emebed)
    return new_embeddings, remove_prv_chunk, chunk2embed


def update_chunks(prv_response, new_step, embedding_model, token_model, embed_params, api_key):
    prv_chunks = memory_functions.split_chunk_by_punctuation(
        text=prv_response, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
        overlap=embed_params['overlap'], model_name=token_model
    )
    new_response = prv_response + '\n\n' + new_step
    new_chunks = memory_functions.split_chunk_by_punctuation(
        text=new_response, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
        overlap=embed_params['overlap'], model_name=token_model
    )
    # identify new chunks from current chunks
    remove_chunks = []
    for i in range(len(prv_chunks)):
        if prv_chunks[i] != new_chunks[i]:
            remove_chunks.append(i)
    remove_prv_chunk = len(remove_chunks)
    # compute embeddings of new chunks.
    if remove_prv_chunk > 0:
        start = None
        for ri in remove_chunks:
            if start is None or ri < start:
                start = ri
    else:
        start = len(prv_chunks)
    all_chunks = []
    for i in range(start, len(new_chunks)):
        all_chunks.append(new_chunks[i])
    new_embeddings = []
    # batch embedding computation.
    txt2embed = get_text2embed(
        all_chunks=all_chunks, embedding_model=embedding_model, token_model=token_model, api_key=api_key)
    for i in range(start, len(new_chunks)):
        emebed = txt2embed[new_chunks[i]]
        new_embeddings.append(emebed)
    return new_embeddings, remove_prv_chunk, txt2embed


def compute_batch_embed(texts, embedding_model, token_model, embed_params, api_key):
    """
    compute embeddings in batch, to avoid duplicated computation on chunks.
    :return:
    """
    all_chunks = set()
    for ti in texts:
        chunks = memory_functions.split_chunk_by_punctuation(
            text=ti, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
            overlap=embed_params['overlap'], model_name=token_model
        )
        if len(chunks) == 0:
            print('WARNING: no chunks after splitting:', len(ti))
        for ci in chunks:
            all_chunks.add(ci)
    all_chunks = list(all_chunks)
    if len(all_chunks) == 0:
        all_chunks = ['empty response']
    # batch embedding computation.
    chunk2embed = get_text2embed(
        all_chunks=all_chunks, embedding_model=embedding_model, token_model=token_model, api_key=api_key)
    text2embed = {}
    for ti in texts:
        chunks = memory_functions.split_chunk_by_punctuation(
            text=ti, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
            overlap=embed_params['overlap'], model_name=token_model
        )
        all_embeds = []
        for ci in chunks:
            embed = chunk2embed[ci]
            all_embeds.append(embed)
        text2embed[ti] = all_embeds
    return text2embed


def get_text2embed(all_chunks, embedding_model, token_model, api_key):
    """
    compute chunk embeddings in parallel.
    :return:
    """
    new_chunks = []
    for ci in all_chunks:
        if len(ci) > 0:
            new_chunks.append(ci)
    if len(new_chunks) == 0:
        print('WARNING: no chunks for embedding:', len(all_chunks), len(new_chunks))
    all_embeds = batch_llm_embedding(texts=new_chunks, token_model=token_model, model=embedding_model, api_key=api_key)
    chunk2embed = {}
    for i in range(len(all_chunks)):
        ci = all_chunks[i]
        embed = all_embeds[i, :]
        chunk2embed[ci] = embed
    return chunk2embed


def compute_step_embeddings(act_list, cur_step, embedding_model, token_model, api_key):
    """
    compute embeddings for different action list.
    :return:
    """
    step_embeds = []  # [action-id, sub-step, start, embedding]
    for i, si in enumerate(act_list):
        aid, pos = si
        start, end = pos
        if start == end:  # do not compute embedding for empty text.
            continue
        step_txt = cur_step[start:end]
        emb = step_llm_embedding(text=step_txt, model=embedding_model, token_model=token_model, api_key=api_key)
        step_embeds.append([aid, i, pos, emb])
    return step_embeds


def batch_llm_embedding(texts, token_model, model='text-embedding-3-small', api_key=''):
    if model.startswith('text-embedding-3'):
        token_model = 'cl100k_base'
    encoder = tiktoken.get_encoding(token_model)
    all_embeds = []
    sub_texts = []
    num_tokens = 0
    for ti in texts:
        if num_tokens >= 4000:
            response = embedding(model=model, input=sub_texts, api_key=api_key, encoding_format="float")
            sub_embeds = np.array([dp['embedding'] for dp in response.data])
            all_embeds.append(sub_embeds)
            sub_texts.clear()
            num_tokens = 0
        # constrain number of tokens
        tokens = encoder.encode(ti)
        if len(tokens) > 6000:
            sub_texts.append(encoder.decode(tokens[:6000]))
            num_tokens += 6000
        else:
            sub_texts.append(ti)
            num_tokens += len(tokens)
    if len(sub_texts) > 0:
        response = embedding(model=model, input=sub_texts, api_key=api_key, encoding_format="float")
        sub_embeds = np.array([dp['embedding'] for dp in response.data])
        all_embeds.append(sub_embeds)
    all_embeds = np.concatenate(all_embeds, axis=0)
    return all_embeds


def step_llm_embedding(text, token_model, model='text-embedding-3-small', api_key=''):
    encoder = tiktoken.get_encoding(token_model)
    tokens = encoder.encode(text)
    if len(tokens) > 8000:  # prevent too long text
        target_text = [encoder.decode(tokens[:8000])]
    else:
        target_text = [text]
    response = embedding(model=model, input=target_text, api_key=api_key, encoding_format="float")
    return np.squeeze(np.array([dp['embedding'] for dp in response.data]))
