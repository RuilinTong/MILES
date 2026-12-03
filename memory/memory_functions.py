# -*-coding:utf8-*-

# functions using instruction for LLM to generate required information

import copy
import os
import pickle
import numpy as np
import re
import gc
import tiktoken

from generator import embedding as llm_embed


# Part 1: ========================= Basic text to embedding functions =========================


def find_end_positions(sub_string, full_string):
    pos = [mi.end() for mi in re.finditer(sub_string, full_string)]
    return pos


def split_by_pattern(new_text, pattern):
    pos = find_end_positions(sub_string=pattern, full_string=new_text)  # change to finditer.
    if len(pos) == 0:
        return [new_text]
    sens = []
    last_end = 0
    for pi in pos:
        sens.append(new_text[last_end:pi])
        last_end = pi
    if last_end < len(new_text):
        sens.append(new_text[last_end:len(new_text)])
    return sens


def split_into_sentence(text):
    """
    split text by punctuations.
    :return:
    """
    new_text = copy.deepcopy(text)
    sens = split_by_pattern(new_text=new_text, pattern='. ')
    valid_sen = []
    for si in sens:
        new_si = copy.deepcopy(si)
        sub_sens = split_by_pattern(new_text=new_si, pattern=', ')
        for nsi in sub_sens:
            valid_sen.append(nsi)
    return valid_sen


def split_chunk_by_punctuation(text, chunk_len, min_tokens, overlap, model_name):
    """
    split text into chunks by punctuation
    :return:
    """
    ori_len = len(text)
    # build tokenizer
    encoder = tiktoken.get_encoding(model_name)
    # split text by punctuations.
    sub_sents = split_into_sentence(text=text)
    # merge sentences with minimum length.
    text_chunks = []
    cur_chunk = ''
    for i, si in enumerate(sub_sents):
        cur_chunk = cur_chunk + si
        tokens = encoder.encode(cur_chunk)
        if len(tokens) >= min_tokens or i == len(sub_sents) - 1:
            text_chunks.append(copy.deepcopy(cur_chunk))
            cur_chunk = ''
    if len(cur_chunk) > 0:
        tokens = encoder.encode(cur_chunk)
        if len(tokens) < int(min_tokens * 0.5) and len(text_chunks) > 0:  # merge chunks if there are too few tokens.
            text_chunks[-1] = text_chunks[-1] + cur_chunk
        else:
            text_chunks.append(copy.deepcopy(cur_chunk))
    # check length to ensure no information lost.
    new_len = 0
    for ti in text_chunks:
        new_len += len(ti)
    if new_len != ori_len:
        print('length mismatch during split chunks')
    # compute embedding overlapped chunks
    text_contents = []
    if chunk_len >= len(text_chunks):
        text_contents = [''.join(text_chunks)]
        return text_contents
    start = 0
    end = start + chunk_len
    while True:
        if end >= len(text_chunks):
            text_contents.append(''.join(text_chunks[start:end]))
            break
        text_contents.append(''.join(text_chunks[start:end]))
        start = start + chunk_len - overlap
        end = min(start + chunk_len, len(text_chunks))
    return text_contents


def text_to_embeddings(text, min_tokens, chunk_len, overlap, model_name, embedding_model, api_key):
    """
    compute embeddings for each chunk, to build training dataset for matching condition.
    :return:
    """
    text_chunks = split_chunk_by_punctuation(
        text=text, chunk_len=chunk_len, min_tokens=min_tokens, overlap=overlap, model_name=model_name)
    embeddings = []
    for chunk in text_chunks:
        emb = llm_embed.llm_embedding(texts=chunk, model=embedding_model, api_key=api_key)
        embeddings.append(emb)
    return embeddings


def extract_instruction(sumed_step):
    instruction = copy.deepcopy(sumed_step)
    if '<general_instruction>' in instruction:
        instruction = instruction.replace('<general_instruction>', '')
    if '</general_instruction>' in instruction:
        instruction = instruction.replace('</general_instruction>', '')
    instruction = instruction.strip()
    return instruction


# Part 2: ========================= Load MCTS data for training =========================


def load_sample_from_mcts(mcts_path, correct_answer, evaluator):
    """
    load samples from MCTS for training application conditions.
    """
    path_files = [fi for fi in os.listdir(mcts_path) if fi.startswith('reasoning_path')]
    id2data = {}  # previous context, finish path, correctness, next_objective, top sims.
    total_res = len(path_files)
    correct_res = 0
    for fi in path_files:
        full_file = os.path.join(mcts_path, fi)
        with open(full_file, 'rb') as fr:
            data_dict = pickle.load(fr)
        ans = evaluator.extract_answer(data_dict['finish_path'])
        crt = evaluator.check_answers_equiv(ans, correct_answer)
        if crt:
            correct_res += 1
        if len(data_dict['id2pos']) > 0:
            for aid in data_dict['id2pos'].keys():
                if aid not in id2data:
                    id2data[aid] = []
                for j, pi in enumerate(data_dict['id2pos'][aid]):
                    start, end = pi
                    if data_dict['previous_res'].endswith('\n\n'):
                        context = data_dict['previous_res'] + data_dict['finish_path'][:start]
                    else:
                        context = data_dict['previous_res'] + '\n\n' + data_dict['finish_path'][:start]
                    objective = data_dict['id2obj'][aid][j]
                    cur_data = {
                        'context': context,
                        'finish_path': data_dict['finish_path'],
                        'correctness': crt,
                        'objective': objective,
                        'question': data_dict['question']
                    }
                    id2data[aid].append(cur_data)
        if len(data_dict['previous_actions']) > 0:
            for aid in data_dict['previous_actions'].keys():
                if aid not in id2data:
                    id2data[aid] = []
                for pi in data_dict['previous_actions'][aid]:
                    start, end = pi
                    context = data_dict['previous_res'][:start]
                    cur_data = {
                        'context': context,
                        'finish_path': data_dict['finish_path'],
                        'correctness': crt,
                        'objective': None,
                        'question': data_dict['question']
                    }
                    id2data[aid].append(cur_data)
    return id2data, total_res, correct_res


def load_tree_data(tree_path, min_crt):
    """
    load data for training matching conditions.
    :return:
    """
    path_file = os.path.join(tree_path, 'paths.pkl')
    with open(path_file, 'rb') as fr:
        all_paths = pickle.load(fr)
    aid2cxt = {}
    cxt2embed = {}
    cxt2obj = {}
    aid2input = {}
    input2embed = {}
    for pi_crt in all_paths:
        cxt = ''
        all_embeddings = []
        pi, crt = pi_crt  # path and correctness.
        for nid in pi:
            node_file = os.path.join(tree_path, 'node_data_' + str(nid) + '.pkl')
            with open(node_file, 'rb') as fr:
                save_dict = pickle.load(fr)
            solution_trace = save_dict['solution_trace']
            action_id = save_dict['action_id']
            objective = save_dict['objective']
            chunk_embeddings = save_dict['chunk_embeddings']
            remove_prv_chunks = save_dict['remove_prv_chunks']
            start2chunk = save_dict['start2chunk']
            # compute success rate.
            uct_data = save_dict['reward']
            reward, visit = uct_data
            success_rate = reward / visit
            # input embeddings.
            act_input_data = save_dict['aid2inputs']  # load action related inputs and conditions.
            if len(act_input_data) > 0:
                act_inputs, in2emb = act_input_data
            else:
                act_inputs = {}
                in2emb = {}
            depth = len(solution_trace)
            cur_step = solution_trace[depth]
            if depth == 1:  # root node
                cxt = cxt + cur_step + '\n\n'
                all_embeddings = all_embeddings + chunk_embeddings
                continue
            # combine embeddings for context.
            all_embeddings = all_embeddings[:-remove_prv_chunks] + chunk_embeddings
            if action_id is not None:  # TODO: need to change data structure of action-id.
                for aid in action_id.keys():  # process context and context embedding.
                    if aid not in aid2cxt:
                        aid2cxt[aid] = []
                    for j in range(len(action_id[aid])):
                        start, end = action_id[aid][j]
                        a_cxt = copy.deepcopy(cxt) + cur_step[:start]
                        aid2cxt[aid].append([a_cxt, crt])  # load correctness
                        # only collect positive or negative actions with success rate is high enough.
                        if success_rate >= min_crt:  # only boost data from high accuracy data.
                            if a_cxt not in cxt2obj:
                                cxt2obj[a_cxt] = [objective[aid][j]]
                            else:
                                cxt2obj[a_cxt].append(objective[aid][j])
                        rep_pos, rep_embed = start2chunk[start]
                        a_embed = all_embeddings[:rep_pos] + rep_embed
                        cxt2embed[a_cxt] = a_embed  # one context should have on unique embeddings.
                # process input and embeddings.
                for aid in act_inputs.keys():
                    if aid not in aid2input:
                        aid2input[aid] = act_inputs[aid]
                    else:
                        aid2input[aid] = aid2input[aid] + act_inputs[aid]
                for a_in in in2emb.keys():
                    if a_in not in input2embed:
                        input2embed[a_in] = in2emb[a_in]
            cxt = cxt + solution_trace[depth] + '\n\n'  # make context for actions.
    return aid2cxt, cxt2obj, cxt2embed, aid2input, input2embed


def prepare_training_data(mcts_path, memory_path, min_crt):
    tree_paths = [os.path.join(mcts_path, fi) for fi in os.listdir(mcts_path) if fi.startswith('mcts_')]
    all_aid2cxt = {}
    all_cxt2obj = {}
    all_cxt2id = {}
    all_aid2inp = {}
    all_inp2id = {}
    for fi in sorted(tree_paths):  # need to sort.
        tree_id = os.path.basename(fi).split('_')[-1]
        aid2cxt, cxt2obj, cxt2embed, aid2input, input2embed = load_tree_data(tree_path=fi, min_crt=min_crt)
        for aid in aid2cxt.keys():
            if aid not in all_aid2cxt:
                all_aid2cxt[aid] = aid2cxt[aid]
            else:
                all_aid2cxt[aid] = all_aid2cxt[aid] + aid2cxt[aid]
        for ci in cxt2obj.keys():
            if ci not in all_cxt2obj:
                all_cxt2obj[ci] = cxt2obj[ci]
            else:
                all_cxt2obj[ci] = all_cxt2obj[ci] + cxt2obj[ci]
        cxt2embed_file = os.path.join(memory_path, 'cxt2embed_' + tree_id + '.pkl')
        with open(cxt2embed_file, 'wb') as fw:
            pickle.dump(cxt2embed, fw)
        for ci in cxt2embed.keys():
            all_cxt2id[ci] = tree_id
        del cxt2embed
        gc.collect()
        # process action input and dump embeddings.
        for aid in aid2input.keys():
            if aid not in all_aid2inp:
                all_aid2inp[aid] = aid2input[aid]
            else:
                all_aid2inp[aid] = all_aid2inp[aid] + aid2input[aid]
        input2embed_file = os.path.join(memory_path, 'input2embed_' + tree_id + '.pkl')
        for a_in in input2embed.keys():
            all_inp2id[a_in] = tree_id
        with open(input2embed_file, 'wb') as fw:
            pickle.dump(input2embed, fw)
    return all_aid2cxt, all_cxt2obj, all_cxt2id, all_aid2inp, all_inp2id


def remove_context_embedding_file(memory_path):
    embedding_files = [os.path.join(memory_path, fi) for fi in os.listdir(memory_path) if fi.startswith('cxt2embed_')]
    for fi in embedding_files:
        os.remove(fi)
    input_files = [os.path.join(memory_path, fi) for fi in os.listdir(memory_path) if fi.startswith('input2embed_')]
    for fi in input_files:
        os.remove(fi)


def convert_to_training_data(cxt_crt_list):
    train_data = {}  # context to list of correctness
    for ci in cxt_crt_list:
        cxt, crt = ci
        if cxt not in train_data:
            train_data[cxt] = [crt]
        else:
            train_data[cxt].append(crt)
    return train_data


def load_mcts_data(mcts_path):
    target_file = os.path.join(mcts_path, 'all_responses.pkl')
    with open(target_file, 'rb') as fr:
        all_res = pickle.load(fr)
        correct_ans = pickle.load(fr)
    return all_res, correct_ans


def extract_context_correctness(action_data):
    cxt2crt = {}
    for ai in action_data:
        cxt = ai['context']
        crt = ai['correctness']
        if cxt not in cxt2crt:
            cxt2crt[cxt] = [crt]
        else:
            cxt2crt[cxt].append(crt)
    return cxt2crt


def get_negative_samples(obj_embed_array, cxt2obj, proportion, obj2id, memory_path):
    """
    compute negative samples based on current context and objective, to improve data efficiency.
    :return:
    """
    neg_aid2data = {}
    slt_acts = int(obj_embed_array.shape[0] * proportion)
    # load all obj2embed
    all_ids = set()
    for oi in obj2id.keys():
        all_ids.add(obj2id[oi])
    all_obj2embed = {}
    for tree_id in all_ids:
        obj_file = os.path.join(memory_path, 'obj2embed_' + tree_id + '.pkl')
        with open(obj_file, 'rb') as fr:
            obj2embed = pickle.load(fr)
        for obj in obj2embed.keys():
            all_obj2embed[obj] = obj2embed[obj]
    for ci in cxt2obj.keys():
        for obj in cxt2obj[ci]:
            obj_embed = all_obj2embed[obj]
            sim = compute_cos_sim(embedding=obj_embed, matrix=obj_embed_array)
            sorted_ids = np.argsort(sim)
            for i in range(slt_acts):
                neg_aid = int(sorted_ids[i])
                if neg_aid not in neg_aid2data:
                    neg_aid2data[neg_aid] = {ci: [False]}
                if ci not in neg_aid2data[neg_aid]:
                    neg_aid2data[neg_aid][ci] = [False]
                else:
                    neg_aid2data[neg_aid][ci].append(False)
    return neg_aid2data


def get_positive_samples(obj_embed_array, cxt2obj, proportion, obj2id, memory_path):
    """
    compute positive samples based on current context and objective, to improve data efficiency.
    :return:
    """
    pos_aid2data = {}
    slt_acts = int(obj_embed_array.shape[0] * proportion)
    # load all obj2embed
    all_ids = set()
    for oi in obj2id.keys():
        all_ids.add(obj2id[oi])
    all_obj2embed = {}
    for tree_id in all_ids:
        obj_file = os.path.join(memory_path, 'obj2embed_' + tree_id + '.pkl')
        with open(obj_file, 'rb') as fr:
            obj2embed = pickle.load(fr)
        for obj in obj2embed.keys():
            all_obj2embed[obj] = obj2embed[obj]
    for ci in cxt2obj.keys():
        for obj in cxt2obj[ci]:
            obj_embed = all_obj2embed[obj]
            sim = compute_cos_sim(embedding=obj_embed, matrix=obj_embed_array)
            sorted_ids = np.flip(np.argsort(sim), axis=0)
            for i in range(slt_acts):
                pos_aid = int(sorted_ids[i])
                if pos_aid not in pos_aid2data:
                    pos_aid2data[pos_aid] = {ci: [True]}
                if ci not in pos_aid2data[pos_aid]:
                    pos_aid2data[pos_aid][ci] = [True]
                else:
                    pos_aid2data[pos_aid][ci].append(True)
    return pos_aid2data


def check_train_data(memory_path, all_aid2cxt, all_cxt2obj, all_cxt2id, all_obj2id):
    """
    check training data to ensure all related data can be loaded.
    :return:
    """
    bad_cxt = []
    id2cxt = {}
    # context with file id
    for aid in all_aid2cxt.keys():
        for ci in all_aid2cxt[aid]:
            cxt, crt = ci
            if cxt not in all_cxt2id:
                bad_cxt.append(cxt)
                continue
            fid = all_cxt2id[cxt]
            if fid not in id2cxt:
                id2cxt[fid] = [cxt]
            else:
                id2cxt[fid].append(cxt)
    # context embeddings can be loaded
    for idx in id2cxt.keys():
        cxt2embed_file = os.path.join(memory_path, 'cxt2embed_' + idx + '.pkl')
        with open(cxt2embed_file, 'rb') as fr:
            cxt2embed = pickle.load(fr)
        for ci in id2cxt[idx]:
            if ci not in cxt2embed:
                bad_cxt.append(ci)
    # all the objective can be loaded.
    bad_objs = []
    id2objs = {}
    bad_cxt_set = set(bad_cxt)
    for ci in all_cxt2obj.keys():
        if ci in bad_cxt_set:
            continue
        for obj in all_cxt2obj[ci]:
            if obj not in all_obj2id:
                bad_objs.append(obj)
                continue
            fid = all_obj2id[obj]
            if fid not in id2objs:
                id2objs[fid] = [obj]
            else:
                id2objs[fid].append(obj)
    # all objective can be loaded
    for idx in id2objs.keys():
        obj2embed_file = os.path.join(memory_path, 'obj2embed_' + idx + '.pkl')
        with open(obj2embed_file, 'rb') as fr:
            obj2embed = pickle.load(fr)
        for obj in id2objs[idx]:
            if obj not in obj2embed:
                bad_objs.append(obj)
    return set(bad_cxt), set(bad_objs)


def remove_bad_samples(all_aid2cxt, all_cxt2obj, all_cxt2id, all_obj2id, bad_cxt, bad_obj):
    if len(bad_cxt) == 0 and len(bad_obj) == 0:
        return all_aid2cxt, all_cxt2obj, all_cxt2id, all_obj2id
    new_aid2cxt = {}
    for aid in all_aid2cxt.keys():
        new_cxt = []
        for ci in all_aid2cxt[aid]:
            if ci[0] not in bad_cxt:
                new_cxt.append(ci)
        if len(new_cxt) > 0:
            new_aid2cxt[aid] = new_cxt
    new_cxt2obj = {}
    for cxt in all_cxt2obj.keys():
        if cxt in bad_cxt:
            continue
        new_obj = []
        for obj in all_cxt2obj[cxt]:
            if obj not in bad_obj:
                new_obj.append(obj)
        new_cxt2obj[cxt] = new_obj
    return new_aid2cxt, new_cxt2obj, all_cxt2id, all_obj2id


# Part 3: ========================= Basic functions for memory =========================


def compute_cos_sim(embedding, matrix):
    # l2 normalize
    normed_emb = embedding / np.linalg.norm(embedding, ord=2)
    normed_mat = matrix / np.expand_dims(np.linalg.norm(matrix, ord=2, axis=1), axis=1)
    # compute inner product
    sim = np.sum(np.expand_dims(normed_emb, axis=0) * normed_mat, axis=1)
    return sim
