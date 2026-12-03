# -*-coding:utf8-*-

import copy
import os
import numpy as np
import pickle
import gc
import random
import torch

from memory import memory_functions
from memory import condition_model
from memory import sequence_space


class MatchingCondition(object):
    def __init__(self, action, target_aid, data, match_params, local_path, verbose=False):
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.action = action  # list of actions.
        self.target_aid = target_aid
        self.data = data  # context to correctness.
        self.match_params = match_params
        self.verbose = verbose
        self.max_keys = None
        self.train_params = self.match_params['train_params']

        # learnable parts
        self.cxt2embed = {}
        self.correctness = {}
        self.key_embeddings = {}  # center and effective range
        self.combinations = {}  # combination of embeddings
        self.embed_count = 0
        self.predictors = []  # MLP to predict success rate.
        self.converter = None
        self.post_obj_embed = None  # new average objective embedding from successful paths.
        self.reward_stat = []  # [mean, std] of prediction on positive data.

    def update_data(self, data):
        self.data = copy.deepcopy(data)
        self.train_params = self.match_params['train_params']

    def reset(self):  # matching parameters
        self.key_embeddings.clear()
        self.combinations.clear()
        self.predictors.clear()
        self.cxt2embed.clear()
        self.embed_count = 0

    def convert_to_embeddings(self):
        # restart from building training data.
        self.correctness.clear()
        for aid in self.data.keys():
            self.correctness[aid] = []
            for ci in self.data[aid].keys():
                correctness = self.data[aid][ci]
                if ci not in self.cxt2embed:
                    embeddings = memory_functions.text_to_embeddings(
                        text=ci, min_tokens=self.match_params['min_tokens'],
                        chunk_len=self.match_params['chunk_len'],
                        overlap=self.match_params['overlap'],
                        model_name=self.match_params['model_name'],
                        embedding_model=self.match_params['embed_model'],
                        api_key=self.match_params['api_key']
                    )
                    embeddings = np.stack(embeddings, axis=0)
                    self.cxt2embed[ci] = embeddings
                self.correctness[aid] = self.correctness[aid] + correctness
        if self.verbose:
            self.log_data_property()

    def get_space_bases(self, base_data, obj_data, aid2embed, use_data=True):
        """
        using k-means to extract embedding centers as base vectors, to convert sequence into fix dimensional space.
        add support for applying input condition and objective for basis.
        :return:
        """
        all_embeds = []
        emb_id2pos = {}
        exclude_cxt = set()
        if use_data:
            cxt2crt = {}
            for aid in self.data.keys():
                for ci in self.data[aid]:
                    if ci not in cxt2crt:
                        cxt2crt[ci] = self.data[aid][ci]
                    else:
                        cxt2crt[ci] = cxt2crt[ci] + self.data[aid][ci]
            for ci in cxt2crt.keys():
                if int(np.sum(cxt2crt[ci])) == 0:
                    exclude_cxt.add(ci)
        all_chunks = set()
        # collect all embeddings as pseudo key-embeddings.
        for ci in base_data.keys():
            if use_data and ci in exclude_cxt:
                # do not collect basis from negative samples.
                continue
            # consider overlapped context.
            cxt_chunks = memory_functions.split_chunk_by_punctuation(
                text=ci, min_tokens=self.match_params['min_tokens'],
                chunk_len=self.match_params['chunk_len'],
                overlap=self.match_params['overlap'],
                model_name=self.match_params['model_name']
            )  # covert to chunks:
            for i, cki in enumerate(cxt_chunks):
                if cki in all_chunks:  # prevent duplicated chunk embeddings.
                    continue
                all_embeds.append(base_data[ci][i, :])
                emb_id2pos[len(all_embeds) - 1] = [ci, i]
                all_chunks.add(cki)
            if len(all_embeds) >= 20000:  # set maximum training chunks.
                break
        # use k-means to get centers as space bases.
        if self.verbose:
            print('all chunks for cluster is:', len(all_chunks))
        if len(all_embeds) > 20000:
            all_embeds = random.sample(all_embeds, 20000)
        all_embeds = np.stack(all_embeds, axis=0)
        self.max_keys = min(
            max(int(len(all_chunks) * self.match_params['max_key']), 5),
            512
        )
        best_labels, best_centers, best_inertia = sequence_space.sequence_kmeans(
            emb_array=all_embeds, n_clusters=self.max_keys, n_init=10, max_iter=300, tol=1e-4,
            init="k-means++", random_state=None, return_inertia=True, use_cuda=self.train_params['use_cuda']
        )
        del all_embeds
        gc.collect()
        # objective data for computing basis.
        all_obj_embeds = []
        for ci in obj_data.keys():
            all_obj_embeds.append(obj_data[ci])
        if self.verbose:
            print('all objectives for cluster is:', len(all_obj_embeds))
        obj_keys = min(
            max(int(len(all_obj_embeds) * self.match_params['max_key']), 5),
            512
        )
        if len(all_obj_embeds) > 20000:
            all_obj_embeds = random.sample(all_obj_embeds, 20000)
        all_obj_embeds = np.stack(all_obj_embeds, axis=0)
        obj_labels, obj_centers, obj_inertia = sequence_space.sequence_kmeans(
            emb_array=all_obj_embeds, n_clusters=obj_keys, n_init=10, max_iter=300, tol=1e-4,
            init="k-means++", random_state=None, return_inertia=True, use_cuda=self.train_params['use_cuda']
        )
        # combine input and objective centers as basis.
        best_centers = best_centers + obj_centers
        for aid in aid2embed:  # add objective embedding as part of sequence space basis.
            best_centers.append(aid2embed[aid])
        weight_matrix = torch.tensor(np.stack(best_centers, axis=0), dtype=torch.float32)
        self.converter = sequence_space.SequenceConverter(weight_matrix=weight_matrix)
        return best_centers

    def gradual_identify_key_embeddings(self, obj_data, aid2embed, input2embed=None):
        """
        get key embeddings by k-means and build converter.
        :return:
        """
        total_count = int(np.sum([len(self.correctness[aid]) for aid in self.correctness.keys()]))
        pos_count = int(np.sum([np.sum(self.correctness[aid]) for aid in self.correctness.keys()]))
        neg_count = total_count - pos_count
        if pos_count < 5 or neg_count < 5:
            if self.verbose:
                print('not enough data for training model', pos_count, neg_count)
            return
        # compute basis from related inputs and conditions.
        if input2embed is not None:
            base_data = input2embed
            use_data = False
        else:
            base_data = {}
            for aid in self.data.keys():
                for ci in self.data[aid].keys():
                    base_data[ci] = self.cxt2embed[ci]
            use_data = True
        centers = self.get_space_bases(base_data=base_data, obj_data=obj_data, aid2embed=aid2embed, use_data=use_data)
        if self.verbose:
            print('get space bases:', len(centers))
        for ci in centers:
            self.key_embeddings[self.embed_count] = [ci, 0.0]
            self.embed_count += 1

    def train_predictors(self):
        # check data validity
        if len(self.key_embeddings) <= 2:
            if self.verbose:
                print('too few key embeddings for training model', len(self.key_embeddings))
            return
        total_count = int(np.sum([len(self.correctness[aid]) for aid in self.correctness.keys()]))
        pos_count = int(np.sum([np.sum(self.correctness[aid]) for aid in self.correctness.keys()]))
        neg_count = total_count - pos_count
        if pos_count < 5 or neg_count < 5:
            if self.verbose:
                print('not enough data for training model', pos_count, neg_count)
            return
        # prepare data
        all_data = {}
        for aid in self.data.keys():
            a_data = prepare_training_data(
                converter=self.converter, cxt2embed=self.cxt2embed,
                cxt2crt=self.data[aid], use_cuda=self.train_params['use_cuda']
            )
            all_data[aid] = a_data
        # train multiple model for ensemble and reduce overfitting.
        for i in range(self.match_params['models'] * 2):
            # split dataset
            train_data = {}
            val_data = {}
            for aid in all_data.keys():
                a_train, a_val = split_dataset(all_data=all_data[aid], val_rate=self.train_params['val_rate'])
                train_data[aid] = a_train
                val_data[aid] = a_val
            # train model
            model, best_acc = condition_model.train_predictor(
                data=train_data, target_aid=self.target_aid, val_data=val_data,
                in_dim=len(self.key_embeddings), train_params=self.train_params
            )
            if best_acc <= 0.5:  # model cannot correctly predict.
                continue
            model.eval()
            model.cpu()
            # append_model
            self.predictors.append(model)
            if len(self.predictors) == self.match_params['models']:
                break
        # compute stat for data of target aid
        if self.train_params['use_cuda']:
            for mi in self.predictors:
                mi.cuda()
        all_pos_prob = []
        for di in all_data[self.target_aid]:
            if di[1] == 0:
                continue
            sp, lab = di
            if self.train_params['use_cuda']:
                sp = sp.cuda()
            sp = torch.unsqueeze(sp, dim=0)
            probs = []
            for mi in self.predictors:
                out = mi(sp).detach().cpu().numpy()  # only predict for target action-id.
                probs.append(out[0][1])  # probability of success.
            all_pos_prob.append(np.mean(probs))
        if self.train_params['use_cuda']:
            for mi in self.predictors:
                mi.cpu()
        mean_prob = np.mean(all_pos_prob)
        std_prob = np.std(all_pos_prob)
        self.reward_stat = [mean_prob, std_prob]

    def estimate_success_rate(self, reasoning_chunks):
        """
        estimate success rate based on trained models.
        :return:
        """
        if isinstance(reasoning_chunks, list):
            matrix = np.stack(reasoning_chunks, axis=0)
        else:
            matrix = reasoning_chunks
        input_chunks = torch.tensor(matrix, dtype=torch.float32)
        if self.train_params['use_cuda']:
            input_chunks = input_chunks.cuda()
            self.converter.cuda()
        data = self.converter(input_chunks, pool=True)
        sp = torch.unsqueeze(data, dim=0)
        if self.train_params['use_cuda']:
            sp = sp.cuda()
        probs = []
        for mi in self.predictors:
            mi.eval()
            if self.train_params['use_cuda']:
                mi.cuda()
            out = mi(sp).detach().cpu().numpy()  # only predict for target action-id.
            probs.append(out[0][1])  # probability of success.
            if self.train_params['use_cuda']:
                mi.cpu()
        avg_prob = np.mean(probs)  # use model ensemble to get robust estimation.
        if self.train_params['use_cuda']:
            self.converter.cpu()
        return avg_prob

    def get_reward_confidence(self, reward):
        if len(self.reward_stat) == 0:  # if the predictor is not trained, we assume the confidence is low.
            return -3.0
        mean_prob, std_prob = self.reward_stat
        conf = (reward - mean_prob) / (std_prob + 1e-8)
        return conf

    def get_sequence_representation(self, reasoning_chunks):
        if isinstance(reasoning_chunks, list):
            matrix = np.stack(reasoning_chunks, axis=0)
        else:
            matrix = reasoning_chunks
        input_chunks = torch.tensor(matrix, dtype=torch.float32)
        if self.train_params['use_cuda']:
            input_chunks = input_chunks.cuda()
            self.converter.cuda()
        data = self.converter(input_chunks, pool=True)
        data = data.detach().cpu().numpy()
        if self.train_params['use_cuda']:
            self.converter.cpu()
        return data

    def log_data_property(self):
        total_chunks = 0
        samples = 0
        for aid in self.data.keys():
            for ci in self.data[aid].keys():
                total_chunks += self.cxt2embed[ci].shape[0]
        for aid in self.data.keys():
            a_samples = 0
            for ci in self.data[aid]:
                a_samples += len(self.data[aid][ci])
            samples += a_samples
            print('action:', aid, '\t', 'samples:', a_samples)
        print('samples:', samples, '\t', 'total chunks:', total_chunks)

    def clear_data(self):
        # free memory usage after training.
        self.cxt2embed.clear()
        gc.collect()

    def add_cxt2embed(self, cxt2embed):
        for ci in cxt2embed.keys():
            if ci not in self.cxt2embed:
                self.cxt2embed[ci] = cxt2embed[ci]

    def dump_matching_data(self):
        dump_file = os.path.join(self.local_path, 'matching_data.pkl')
        with open(dump_file, 'wb') as fw:
            pickle.dump(self.key_embeddings, fw)
            pickle.dump(self.combinations, fw)
            pickle.dump(self.embed_count, fw)
            pickle.dump(self.correctness, fw)
            pickle.dump(self.post_obj_embed, fw)
            pickle.dump(self.reward_stat, fw)

    def load_matching_data(self):
        dump_file = os.path.join(self.local_path, 'matching_data.pkl')
        if os.path.exists(dump_file):
            with open(dump_file, 'rb') as fr:
                self.key_embeddings = pickle.load(fr)
                self.combinations = pickle.load(fr)
                self.embed_count = pickle.load(fr)
                self.correctness = pickle.load(fr)
                self.post_obj_embed = pickle.load(fr)
                self.reward_stat = pickle.load(fr)
            return True
        else:
            return False

    def dump_models(self):
        dump_file = os.path.join(self.local_path, 'predictors.pkl')
        if len(self.predictors) > 0:
            for mi in self.predictors:
                mi.cpu()
        if self.converter is not None:
            self.converter.cpu()
        with open(dump_file, 'wb') as fw:
            pickle.dump(self.predictors, fw)
            pickle.dump(self.converter, fw)

    def load_models(self):
        dump_file = os.path.join(self.local_path, 'predictors.pkl')
        if os.path.exists(dump_file):
            with open(dump_file, 'rb') as fr:
                self.predictors = pickle.load(fr)
                self.converter = pickle.load(fr)


def check_chunk_embedding(cxt2embed, match_params):
    bad_contexts = []
    for ci in cxt2embed.keys():
        chunks = memory_functions.split_chunk_by_punctuation(
            text=ci, chunk_len=match_params['chunk_len'], min_tokens=match_params['min_tokens'],
            overlap=match_params['overlap'], model_name=match_params['model_name']
        )
        embed = cxt2embed[ci]
        if int(len(chunks)) != int(embed.shape[0]):
            bad_contexts.append([ci, len(chunks), embed.shape[0]])
    return bad_contexts


def prepare_training_data(converter, cxt2embed, cxt2crt, use_cuda):
    """
    convert each sample into similarities to each key embedding.
    convert to CUDA tensor and use torch computation to compute in batch.
    :return:
    """
    if use_cuda:
        converter.cuda()
    data = []
    for ci in cxt2crt.keys():
        embed_array = cxt2embed[ci]
        embed_array = torch.tensor(embed_array, dtype=torch.float32)
        if use_cuda:
            embed_array = embed_array.cuda()
        seq_vector = converter(embed_array, pool=True).cpu().detach()
        for crt in cxt2crt[ci]:
            data.append([seq_vector, int(crt)])
    if use_cuda:
        converter.cpu()
    return data


def split_dataset(all_data, val_rate=0.1):
    """
    split dataset into training and validation dataset.
    :return:
    """
    pos_ids = []
    neg_ids = []
    for i, si in enumerate(all_data):
        if si[1]:
            pos_ids.append(i)
        else:
            neg_ids.append(i)
    val_num = max(int(min(len(pos_ids), len(neg_ids)) * val_rate), 1)
    pos_val_ids = random.sample(pos_ids, val_num)
    neg_val_ids = random.sample(neg_ids, val_num)
    pos_val_ids = set(pos_val_ids)
    neg_val_ids = set(neg_val_ids)
    train_data = []
    val_data = []
    for i, si in enumerate(all_data):
        if i in pos_val_ids or i in neg_val_ids:
            val_data.append(si)
        else:
            train_data.append(si)
    return train_data, val_data
