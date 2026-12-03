# -*-coding:utf8-*-

import copy
import torch
import numpy as np
import random


class RewardBackbone(torch.nn.Module):
    """
    backbone for computing reward.
    """
    def __init__(self, in_dim, hidden_dim, n_layer=2, in_dropout=0.0):
        super().__init__()
        self.layers = []
        input_dim = in_dim
        for i in range(n_layer):
            if i == 0 and in_dropout > 0:
                dropout_layer = torch.nn.Dropout(p=in_dropout)
                self.layers.append(dropout_layer)
            out_dim = hidden_dim
            bn_layer = torch.nn.BatchNorm1d(num_features=input_dim)
            self.layers.append(bn_layer)
            linear_layer = torch.nn.Linear(in_features=input_dim, out_features=out_dim, bias=True)
            self.layers.append(linear_layer)
            act = torch.nn.ReLU()
            self.layers.append(act)
            input_dim = out_dim
        # add Batch-Norm layer before classification layer.
        bn_layer = torch.nn.BatchNorm1d(num_features=input_dim)
        self.layers.append(bn_layer)
        self.layers = torch.nn.Sequential(*self.layers)  # backbone
        self.out_dim = input_dim
        # simple classification head for pretraining backbone.
        self.temp_out = torch.nn.Linear(in_features=self.out_dim, out_features=2)
        self.out_feat = False

    def forward(self, x):
        out = self.layers(x)
        if not self.out_feat:
            out = self.temp_out(out)
        return out

    def feat_mode(self, out_feat):
        self.out_feat = out_feat


class ActionHead(torch.nn.Module):
    """
    action-specific classification head.
    """
    def __init__(self, aids, heads):
        super().__init__()
        self.heads = torch.nn.ModuleList()
        self.aid2idx = {}
        for i, aid in enumerate(aids):
            self.heads.append(heads[i])
            self.aid2idx[aid] = i
        self.prob_layer = torch.nn.Softmax(dim=-1)
        self.out_prob = False

    def forward(self, x):
        aid2out = {}
        for aid in self.aid2idx.keys():
            head = self.heads[self.aid2idx[aid]]
            out = head(x)
            if self.out_prob:
                out = self.prob_layer(out)
            aid2out[aid] = out
        return aid2out

    def set_out(self, out_prob):
        self.out_prob = out_prob


class RewardPredictor(torch.nn.Module):
    """
    wrapped reward-predictor for
    """
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.backbone.feat_mode(True)
        self.head = head
        self.prob_layer = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        out_feat = self.backbone(x)
        out = self.prob_layer(self.head(out_feat))
        return out


class ClusterDataset(object):
    """
    dataset for multiple actions.
    """
    def __init__(self, data, batch_size):
        self.data = data
        self.batch_size = batch_size
        self.all_data = 0
        self.datasets = {}
        for aid in data.keys():
            a_dataset = MatchingDataset(data=data[aid], batch_size=batch_size)
            self.datasets[aid] = a_dataset
            self.all_data += len(a_dataset)
        self.sub_batch = int(self.batch_size // 2)
        # used for balanced sampling
        aid_list = list(data.keys())
        self.all_aids = copy.deepcopy(aid_list)
        boost_rate = int(self.batch_size // len(aid_list)) + 1
        self.aid_list = np.array(aid_list * boost_rate, dtype=np.int32)

    def __len__(self):
        return self.all_data

    def get_data(self):
        batch_sps = []
        batch_labs = []
        sub_aid_list = np.random.choice(self.aid_list, size=self.sub_batch, replace=False)
        for aid in self.all_aids:
            a_size = int(np.sum(sub_aid_list == aid))
            if a_size > 0:
                sp, lab = self.datasets[aid].get_data(size=a_size * 2)
                batch_sps.append(sp)
                batch_labs.append(lab)
        batch_sps = torch.cat(batch_sps, dim=0)
        batch_labs = torch.cat(batch_labs, dim=0)
        return batch_sps, batch_labs


class MatchingDataset(object):
    def __init__(self, data, batch_size):
        self.data = data
        self.batch_size = batch_size

        # positive and negative index
        self.pos_ids = []
        self.neg_ids = []
        for i, di in enumerate(self.data):  # x: max similarity to each key embedding. y: correctness
            x, y = di
            if int(y) == 1:
                self.pos_ids.append(i)
            else:
                self.neg_ids.append(i)
        if batch_size > len(self.pos_ids):
            pos_boost = int(batch_size // len(self.pos_ids))
            if batch_size % len(self.pos_ids) != 0:
                pos_boost += 1
        else:
            pos_boost = 1
        if batch_size > len(self.neg_ids):
            neg_boost = int(batch_size // len(self.neg_ids))
            if batch_size % len(self.neg_ids) != 0:
                neg_boost += 1
        else:
            neg_boost = 1
        self.pos_ids = np.array(self.pos_ids * pos_boost)
        self.neg_ids = np.array(self.neg_ids * neg_boost)

    def __len__(self):
        return len(self.data)

    def get_data(self, size=None):
        if size is None:
            batch_size = self.batch_size
        else:
            batch_size = size
        # consider data balance.
        pos_ids = np.random.choice(self.pos_ids, size=int(batch_size // 2), replace=False)
        neg_ids = np.random.choice(self.neg_ids, size=int(batch_size // 2), replace=False)
        batch_sp = []
        batch_lab = []
        for idx in pos_ids:
            batch_sp.append(self.data[int(idx)][0])
            batch_lab.append(self.data[int(idx)][1])
        for idx in neg_ids:
            batch_sp.append(self.data[int(idx)][0])
            batch_lab.append(self.data[int(idx)][1])
        batch_sp = torch.stack(batch_sp, dim=0)
        batch_lab = torch.tensor(batch_lab, dtype=torch.long)
        return batch_sp, batch_lab


class ValidationDataset(object):
    def __init__(self, data, batch_size):
        self.data = data
        self.batch_size = batch_size
        self.pos = 0

    def __len__(self):
        return len(self.data)

    def get_data(self):
        start = self.pos
        if start == len(self.data):
            return None
        end = min(len(self.data), start + self.batch_size)
        batch_sp = []
        batch_lab = []
        for idx in range(start, end):
            batch_sp.append(self.data[int(idx)][0])
            batch_lab.append(self.data[int(idx)][1])
        batch_sp = torch.stack(batch_sp, dim=0)
        batch_lab = torch.tensor(batch_lab, dtype=torch.long)
        self.pos = end
        return batch_sp, batch_lab

    def reset(self):
        self.pos = 0


def train_backbone(data, val_data, in_dim, train_params):
    """
    train backbone model for a cluster of actions.
    aims to train model on diverse contexts.
    training backbone aims to recognize general patterns in contexts for similar actions.
    :return:
    """
    hidden_dims = []
    max_dim = min(in_dim, 512)
    cur_dim = min(train_params['hidden_dim'], max_dim)
    hidden_dims.append(cur_dim)
    while cur_dim < max_dim:
        cur_dim = min(cur_dim * 2, max_dim)
        if cur_dim == max_dim:
            hidden_dims.append(cur_dim)
            break
        hidden_dims.append(cur_dim)
    if 'dropout' in train_params and train_params['dropout'] <= 0:
        dropout_rates = [0.0]
    else:
        dropout_rates = [0.6, 0.4, 0.2, 0.0]
    final_model = None
    final_acc = None
    flg_break = False
    for k, h_dim in enumerate(hidden_dims):  # start form small hidden-dim and gradual increase.
        for dp in dropout_rates:
            model = RewardBackbone(in_dim=in_dim, hidden_dim=h_dim, n_layer=train_params['n_layer'], in_dropout=dp)
            model.train()
            if train_params['use_cuda']:
                model.cuda()
            data_loader = ClusterDataset(data=data, batch_size=train_params['batch_size'])
            val_datasets = {}
            for aid in val_data.keys():
                val_dataset = ValidationDataset(data=val_data[aid], batch_size=100)
                val_datasets[aid] = val_dataset
            loss_fn = torch.nn.CrossEntropyLoss()
            # add regularization.
            opt = torch.optim.SGD(params=model.parameters(), lr=train_params['lr'], weight_decay=0.0005)
            best_acc = None
            best_model = copy.deepcopy(model)
            bad_count = 0
            steps = max(train_params['steps'], int(len(data_loader) // train_params['batch_size']) * 3)
            for i in range(steps):
                sp, lab = data_loader.get_data()
                if train_params['use_cuda']:
                    sp = sp.cuda()
                    lab = lab.cuda()
                out = model(sp)
                loss = loss_fn(out, lab)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if i % train_params['eval_step'] == 0:  # add validation and early stop.
                    accs = []
                    for aid in val_data.keys():
                        acc = evaluate_predictor(
                            val_dataset=val_datasets[aid], model=model, use_cuda=train_params['use_cuda'])
                        accs.append(acc)
                    avg_acc = np.mean(accs)  # compute average accuracies for consistency.
                    if best_acc is None or avg_acc > best_acc:
                        best_acc = avg_acc
                        best_model = copy.deepcopy(model)
                        bad_count = 0
                    else:
                        bad_count += 1
                # for binary classification, the best accuracy should be greater than random guess.
                if bad_count == train_params['early_stop'] and best_acc > train_params['min_acc']:
                    break
            if best_acc > train_params['min_acc'] or k == len(hidden_dims) - 1:
                print('achieve target accuracy with hidden dimension:', h_dim,
                      'dropout rate:', dp, 'backbone best accuracy is:', best_acc)
                final_model = best_model
                final_acc = best_acc
                flg_break = True
                break
        if flg_break:
            break
    return final_model, final_acc


def train_head(backbone, target_aid, data, val_data, train_params):
    """
    finetune classification head for each action.
    :return:
    """
    backbone.feat_mode(True)
    head = torch.nn.Linear(in_features=backbone.out_dim, out_features=2)
    if train_params['use_cuda']:
        head.cuda()
    # add positive data of other aids as negative ids
    inc_neg_train = []
    inc_neg_val = []
    for aid in data.keys():
        if aid == target_aid:
            continue
        for di in data[aid]:
            new_di = copy.deepcopy(di)
            new_di[1] = 0
            inc_neg_train.append(new_di)
    if len(inc_neg_train) > len(data[target_aid]) * 0.5:
        inc_neg_train = random.sample(inc_neg_train, int(len(data[target_aid]) * 0.5))
    for aid in val_data.keys():
        if aid == target_aid:
            continue
        for di in val_data[aid]:
            new_di = copy.deepcopy(di)
            new_di[1] = 0
            inc_neg_val.append(new_di)
    if len(inc_neg_val) > len(val_data[target_aid]) * 0.5:
        inc_neg_val = random.sample(inc_neg_val, int(len(val_data[target_aid]) * 0.5))
    data_loader = MatchingDataset(data=data[target_aid] + inc_neg_train, batch_size=train_params['batch_size'])
    val_dataset = ValidationDataset(data=val_data[target_aid] + inc_neg_val, batch_size=100)
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.SGD(params=head.parameters(), lr=train_params['lr'], weight_decay=0.0005)
    best_acc = None
    best_model = copy.deepcopy(head)
    bad_count = 0
    steps = max(train_params['steps'], int(data_loader.pos_ids.shape[0] // train_params['batch_size'] * 2))
    for i in range(steps):
        sp, lab = data_loader.get_data()
        if train_params['use_cuda']:
            sp = sp.cuda()
            lab = lab.cuda()
        feat = backbone(sp).detach()
        out = head(feat)
        loss = loss_fn(out, lab)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % train_params['eval_step'] == 0:  # add validation and early stop.
            acc = evaluate_predictor(
                val_dataset=val_dataset, model=torch.nn.Sequential(backbone, head),
                use_cuda=train_params['use_cuda']
            )
            if best_acc is None or acc > best_acc:
                best_acc = acc
                best_model = copy.deepcopy(head)
                bad_count = 0
            else:
                bad_count += 1
        # for binary classification, the best accuracy should be greater than random guess.
        if bad_count == train_params['early_stop'] and best_acc > train_params['min_acc']:
            break
    print('action', target_aid, ' best accuracy is:', best_acc)
    return best_model, best_acc


def train_predictor(data, target_aid, val_data, in_dim, train_params):
    # train backbone.
    backbone, _ = train_backbone(data=data, val_data=val_data, in_dim=in_dim, train_params=train_params)
    backbone.eval()
    # train action head.
    act_head, best_acc = train_head(
        backbone=backbone, target_aid=target_aid, data=data, val_data=val_data, train_params=train_params)
    # assemble into a whole model.
    predictor = RewardPredictor(backbone=backbone, head=act_head)
    predictor.eval()
    return predictor, best_acc


def evaluate_predictor(val_dataset, model, use_cuda):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        step = 0
        while step <= len(val_dataset):
            data = val_dataset.get_data()
            if data is None:
                break
            sp, lab = data
            if use_cuda:
                sp = sp.cuda()
            out = model(sp).detach().cpu()
            pred = torch.argmax(out, dim=1)
            pred = pred.numpy()
            lab = lab.numpy()
            for i in range(pred.shape[0]):
                if int(pred[i]) == int(lab[i]):
                    correct += 1
                total += 1
            step += 1
    model.train()
    val_dataset.reset()
    acc = correct / total
    return acc
