# -*-coding:utf8-*-

import os
import shutil
import argparse
import yaml
from types import SimpleNamespace

from dataset import math500
from dataset import aime
from dataset import gpqa
from dataset import mmlu_pro
from mcts import monte_carlo_tree_search
from generator import llm_generator
from memory import memory_policy
from memory import data_server
from infer_ts import prm_infer


def force_update_matching_condition(memory, local_path, d_server, llm_gen, sum_gen_params):
    for idx in memory.conditions.keys():
        memory.conditions[idx].reset()
    memory.check_split_action(
        d_server=d_server, mcts_path=local_path, generator=llm_gen, gen_params=sum_gen_params)
    memory.summarize_new_instruction(
        d_server=d_server, mcts_path=local_path, generator=llm_gen, gen_params=sum_gen_params)
    memory.update_action_embedding(d_server=d_server, mcts_path=local_path)
    memory.update_action_conditions(mcts_path=local_path, d_server=d_server)
    memory.dump_memory()
    d_server.dump_index()


def main(opts):
    if not os.path.exists(opts.local_path):
        os.makedirs(opts.local_path)
    if not opts.api_key:  # fall back to the OPENAI_API_KEY environment variable.
        opts.api_key = os.environ.get('OPENAI_API_KEY', '')
    # load data and evaluator
    if opts.dataset == 'math500':
        test_file = os.path.join(opts.data_path, 'test_all.json')
        test_set = math500.load_test_set(test_file=test_file)
        evaluator = math500.MATHEvaluator(answer_markers=['boxed{', '}'])
        question_key = 'problem'
        os.environ['ZS_PROMPT'] = 'direct_answer.txt'
    elif opts.dataset == 'AIME_2025' or opts.dataset == 'AIME_2024':
        test_set = aime.load_test_set(data_path=opts.data_path)
        evaluator = aime.AIMEEvaluator(answer_markers=['boxed{', '}'])
        question_key = 'input'
        os.environ['ZS_PROMPT'] = 'direct_answer.txt'
    elif opts.dataset == 'GPQA-diamond' or opts.dataset == 'GPQA-rest':
        test_set = gpqa.load_gpqa_for_memory(data_path=opts.data_path, data_name=opts.dataset)
        question_key = 'input'
        evaluator = gpqa.GPQAEvaluator(answer_markers=['boxed{', '}'], extract_line=False)
        os.environ['ZS_PROMPT'] = 'direct_answer_choice.txt'
    elif opts.dataset.startswith('MMLU'):
        test_set = mmlu_pro.load_mmlu_pro(data_path=opts.data_path, data_name=opts.dataset.split('/')[1])
        question_key = 'input'
        evaluator = mmlu_pro.MMLUEvaluator(answer_markers=['boxed{', '}'], extract_line=True)
        os.environ['ZS_PROMPT'] = 'direct_answer_choice.txt'
    else:
        raise ValueError('Invalid dataset:', opts.dataset)
    # build generator
    llm_gen = llm_generator.Generator(
        args=opts,
        model_name=opts.model_name,
        api_type='openai',
        api_key=opts.api_key,
        evaluator=None,
        backup_model=opts.backup_model,
        max_try=opts.max_try
    )
    # tree search over test set.
    tree_param = {
        'max_depth': opts.max_depth,
        'max_children': opts.max_children,
        'root_children': opts.root_children,
        'alpha_v': opts.alpha_v,
        'step_temp': opts.step_temp,
        'alpha_acc': opts.alpha_acc,
        'num_zero_shot': opts.num_zero_shot,
        'num_mcts': opts.num_mcts,
        'check_rollouts': opts.check_rollouts,
        'min_ans_prop': opts.min_ans_prop,
        'obj_temp': opts.obj_temp,
        'max_boost': opts.max_boost,
        'boost_step': opts.boost_step,
        'skip_none': opts.skip_none,
        'direct_answer': opts.direct_answer,
        'max_input_tokens': opts.max_input_tokens,
        'expand_root': opts.expand_root
    }
    infer_tree_param = {
        'alpha_v': opts.inf_alpha_v,
        'alpha_acc': opts.inf_alpha_acc,
        'explore_width': opts.explore_width,
        'num_objs': opts.num_objs,
        'obj_act_num': opts.obj_act_num,
        'min_conf': opts.min_conf,
        'obj_temp': opts.inf_obj_temp,
        'max_depth': opts.inf_max_depth,
        'depth_exp': opts.depth_exp,
        'exp_cand': opts.exp_cand,
        'eval_cand': opts.eval_cand,
        'max_path_exp': opts.max_path_exp,
        'cond_prob': opts.inf_cond_prob,
        'balance_expand': opts.balance_expand,
        'update_prior': opts.update_prior,
        'rand_slt': opts.rand_slt
    }
    check_interval = [int(opts.num_rollout * float(ci)) for ci in opts.check_interval.split(',')]
    # build memory
    search_params = {
        'max_tokens': opts.obj_max_tokens,
        'num_select': opts.num_select,
        'embed_model': opts.embed_model,
        'boost_factor': opts.boost_factor,
        'min_crt': opts.min_crt,
        'max_try': opts.max_try,
        'backup_model': opts.backup_model,
        'min_cond_conf': opts.min_cond_conf
    }
    match_params = {
        'max_key': opts.max_key,
        'chunk_len': opts.chunk_len,
        'overlap': opts.overlap,
        'model_name': opts.token_model,
        'embed_model': opts.embed_model,
        'api_key': opts.api_key,
        'min_tokens': opts.min_tokens,
        'min_samples': opts.min_samples,
        'neg_prop': opts.neg_prop,
        'models': opts.cond_models,
        'min_crt': opts.min_crt,
        'neg_num_rate': opts.neg_num_rate,
        'train_params': {
            'val_rate': opts.val_rate,
            'batch_size': opts.batch_size,
            'hidden_dim': opts.hidden_dim,
            'use_cuda': bool(opts.use_cuda),
            'steps': opts.train_steps,
            'eval_step': opts.eval_step,
            'lr': opts.lr,
            'early_stop': opts.early_stop,
            'n_layer': opts.n_layer,
            'min_acc': opts.min_acc
        }
    }
    d_server = data_server.DataServer(
        local_path=os.path.join(opts.local_path, 'data_server'), mcts_path=opts.local_path)
    d_server.load_index()
    action_params = {
        'eff_range': opts.eff_range,
        'min_reclu': opts.min_reclu,
        'max_std_rate': opts.max_std_rate,
        'min_act_size': opts.min_act_size,
        'act_alpha': opts.act_alpha,
        'act_sum_num': opts.act_sum_num,
        'act_clu_rate': opts.act_clu_rate,
        'max_clu_size': opts.max_clu_size,
        'min_ood_act': opts.min_ood_act,
        'center_mom': opts.center_mom
    }
    memory_path = os.path.join(opts.local_path, 'memory')
    action_memory = memory_policy.MemoryPolicy(
        local_path=memory_path, search_params=search_params, api_key=opts.api_key,
        model_name=opts.model_name, prompt_path=opts.prompt_path, match_params=match_params,
        evaluator=evaluator, verbose=bool(opts.verbose), act_params=action_params
    )
    print('load action from memory')
    action_memory.load_memory()
    # Monte-Carlo tree search.
    gen_params = {
        'max_tokens': opts.max_tokens,
        'temp': opts.temp,
        'num_return': 1,
        'embedding_model': opts.embed_model,
        'token_model': opts.token_model,
        'embed_params': {
            'chunk_len': opts.chunk_len,
            'min_tokens': opts.min_tokens,
            'overlap': opts.overlap
        },
        'api_key': opts.api_key
    }
    sum_gen_params = {
        'max_tokens': opts.max_tokens,
        'temp': 0.0,
        'num_return': 1
    }
    correct = 0
    total = 0
    # select answer-consistent samples for MCTS.
    target_set = list(range(len(test_set)))
    if 'start' in opts.force_update:
        force_update_matching_condition(
            memory=action_memory, local_path=opts.local_path, d_server=d_server,
            llm_gen=llm_gen, sum_gen_params=sum_gen_params
        )
        action_memory.dump_memory()
        return
    for i, idx in enumerate(target_set):
        if i < opts.start_sample:
            continue
        mcts_path = os.path.join(opts.local_path, 'mcts_' + str(idx + opts.id_bias))
        infer_path = os.path.join(opts.local_path, 'infer_' + str(idx + opts.id_bias))
        if os.path.exists(mcts_path) or os.path.exists(infer_path):  # skip processed data.
            continue
        print('--- start sample:', idx + opts.id_bias, '---')
        di = test_set[idx]
        # update question for multi-choice task.
        if hasattr(evaluator, 'update_question'):
            evaluator.update_question(question=di[question_key])
        # build MCTS object.
        mcts_gen = monte_carlo_tree_search.MCTSSearcher(
            local_path=mcts_path,
            sample_id=idx + opts.id_bias,
            exploration_weight=opts.exp_weight,
            num_rollouts=opts.num_rollout,
            generator=llm_gen,
            evaluator=evaluator,
            user_question=di[question_key],
            tree_param=tree_param,
            check_interval=check_interval,
            prompt_path=opts.prompt_path,
            gen_params=gen_params,
            verbose=bool(opts.verbose),
            memory=action_memory,
            d_server=d_server
        )
        final_answer = mcts_gen.search_for_result()
        if final_answer is None:  # switch to inference.
            print('--- use prm-based tree search ---')
            mcts_gen.dump_tree()
            infer_path = os.path.join(opts.local_path, 'infer_' + str(idx + opts.id_bias))
            infer_gen = prm_infer.PRMInferTree(
                local_path=infer_path,
                exploration_weight=opts.exp_weight,
                num_rollouts=opts.num_rollout,
                generator=llm_gen,
                evaluator=evaluator,
                user_question=di[question_key],
                tree_param=infer_tree_param,
                prompt_path=opts.prompt_path,
                gen_params=gen_params,
                verbose=bool(opts.verbose),
                memory=action_memory
            )
            infer_gen.init_from_mcts(mcts_path=mcts_path)
            infer_gen.evaluate_and_prune()
            all_answers = infer_gen.search_for_result()
            if all_answers is not None and len(all_answers) > 0:
                sorted_answer = sorted(all_answers.items(), key=lambda x: x[1][0], reverse=True)
                final_answer = sorted_answer[0][0]
                print('sorted answer:')
                for si in sorted_answer:
                    print('\t', si[0], '\t', si[1][0], '\t', si[1][1], '\t', si[1][2])
            else:
                final_answer = None
            infer_gen.dump_tree()
            if os.path.exists(mcts_path):  # remove the MCTS folder; memory updates read every mcts_* folder.
                shutil.rmtree(mcts_path)
            d_server.remove_sample_indexes(sample_id=idx + opts.id_bias)  # remove sample index, not used for training.
        else:  # save tree data and reasoning path
            mcts_gen.boost_pseudo_action()
            mcts_gen.generate_action_input()
            mcts_gen.generate_action_step_embedding()
            mcts_gen.dump_tree()
            mcts_gen.check_nodes()
        action_memory.update_obj2embed(sample_id=idx + opts.id_bias)
        # compute accuracy with MCTS.
        gt_answer = evaluator.extract_answer_from_gold_solution(data_item=di)
        if evaluator.check_answers_equiv(answer_a=final_answer, answer_b=gt_answer):
            correct += 1
        total += 1
        d_server.dump_index()
        print('Extracted answers:', final_answer, 'Ground truth:', gt_answer)
        print('--- finish sample:', idx + opts.id_bias, '---\n')
        print('correct so far:\t', 'correct:', correct, 'total:', total)
        # check action space for splitting or creating actions. train matching condition based on interval.
        if total % opts.train_interval == 0:
            action_memory.check_split_action(
                d_server=d_server, mcts_path=opts.local_path, generator=llm_gen, gen_params=sum_gen_params)
            action_memory.summarize_new_instruction(
                d_server=d_server, mcts_path=opts.local_path, generator=llm_gen, gen_params=sum_gen_params)
            action_memory.update_action_embedding(d_server=d_server, mcts_path=opts.local_path)
            action_memory.update_action_conditions(mcts_path=opts.local_path, d_server=d_server)
        # dump memory after each sample.
        action_memory.dump_memory()
        d_server.dump_index()
        # print tokens
        tokens = llm_gen.get_tokens()
        mem_tokens = action_memory.llm_gen.get_tokens()
        print('total input tokens:', tokens[0] + mem_tokens[0])
        print('total output tokens:', tokens[1] + mem_tokens[1])
        if total == opts.n_sample:
            break
    if 'end' in opts.force_update:
        force_update_matching_condition(
            memory=action_memory, local_path=opts.local_path, d_server=d_server,
            llm_gen=llm_gen, sum_gen_params=sum_gen_params
        )
    if total > 0:
        accuracy = correct / total
        print('test accuracy is:', accuracy, 'correct:', correct, 'total:', total)
    else:  # every question in local_path was processed before this run.
        print('no new questions were processed in this run')
    print('model finger print:', llm_gen.io.get_finger_print())


if __name__ == '__main__':
    parser = argparse.ArgumentParser('MCTS for reasoning')
    # base parameters
    parser.add_argument('--local_path', type=str)
    parser.add_argument('--config_file', type=str)
    parser.add_argument('--api_key', type=str, default='')
    parser.add_argument('--n_sample', type=int)
    parser.add_argument('--force_update', type=str, default='')
    parser.add_argument('--id_bias', type=int, default=0)
    ori_args = parser.parse_args()
    # load configs
    with open(ori_args.config_file, 'r') as stream:
        try:
            param = yaml.safe_load(stream)
        except yaml.YAMLError:
            exit(0)
    ori_args = vars(ori_args)
    ori_args.update(param)
    args = SimpleNamespace(**ori_args)

    print('--- base parameters ---')
    print('script\t\t', 'main_mcts.py')
    print('local_path\t\t', args.local_path)
    print('prompt_path\t\t', args.prompt_path)
    print('model_name\t\t', args.model_name)
    print('token_model\t\t', args.token_model)
    print('embed_model\t\t', args.embed_model)
    print('dataset\t\t', args.dataset)
    print('data_path\t\t', args.data_path)
    print('start_sample\t\t', args.start_sample)
    print('n_sample\t\t', args.n_sample)
    print('id_bias\t\t', args.id_bias)  # for continual on dataset.
    print('\n')
    print('--mode shift parameters ---')
    print('min_ans_prop\t\t', args.min_ans_prop)
    print('check_rollouts\t\t', args.check_rollouts)
    print('\n')
    print('--boost action parameters ---')
    print('max_boost\t\t', args.max_boost)
    print('boost_step\t\t', args.boost_step)
    print('\n')
    print('--- MCTS parameters ---')
    print('num_rollout\t\t', args.num_rollout)
    print('max_depth\t\t', args.max_depth)
    print('max_children\t\t', args.max_children)
    print('root_children\t\t', args.root_children)
    print('check_interval\t\t', args.check_interval)
    print('exp_weight\t\t', args.exp_weight)
    print('alpha_v\t\t', args.alpha_v)
    print('verbose\t\t', args.verbose)
    print('alpha_acc\t\t', args.alpha_acc)
    print('num_zero_shot\t\t', args.num_zero_shot)
    print('num_mcts\t\t', args.num_mcts)
    print('skip_none\t\t', args.skip_none)
    print('direct_answer\t\t', args.direct_answer)
    print('max_input_tokens\t\t', args.max_input_tokens)
    print('expand_root\t\t', args.expand_root)
    print('\n')
    print('--- generator parameters ---')
    print('temp\t\t', args.temp)
    print('step_temp\t\t', args.step_temp)
    print('max_tokens\t\t', args.max_tokens)
    print('max_try\t\t', args.max_try)
    print('backup_model\t\t', args.backup_model)
    print('\n')
    print('--- memory parameters ---')
    print('obj_temp\t\t', args.obj_temp)
    print('num_select\t\t', args.num_select)
    print('boost_factor\t\t', args.boost_factor)
    print('min_crt\t\t', args.min_crt)
    print('min_cond_conf\t\t', args.min_cond_conf)
    print('obj_max_tokens\t\t', args.obj_max_tokens)
    print('\n')
    print('--- matching parameters ---')
    print('max_key\t\t', args.max_key)
    print('chunk_len\t\t', args.chunk_len)
    print('overlap\t\t', args.overlap)
    print('min_samples\t\t', args.min_samples)
    print('min_tokens\t\t', args.min_tokens)
    print('neg_prop\t\t', args.neg_prop)
    print('cond_models\t\t', args.cond_models)
    print('neg_num_rate\t\t', args.neg_num_rate)
    print('\n')
    print('--- train parameters ---')
    print('train_interval\t\t', args.train_interval)
    print('val_rate\t\t', args.val_rate)
    print('batch_size\t\t', args.batch_size)
    print('hidden_dim\t\t', args.hidden_dim)
    print('use_cuda\t\t', args.use_cuda)
    print('train_steps\t\t', args.train_steps)
    print('eval_step\t\t', args.eval_step)
    print('lr\t\t', args.lr)
    print('early_stop\t\t', args.early_stop)
    print('n_layer\t\t', args.n_layer)
    print('min_acc\t\t', args.min_acc)
    print('\n')
    print('--- action parameters ---')
    print('eff_range\t\t', args.eff_range)
    print('min_reclu\t\t', args.min_reclu)
    print('max_std_rate\t\t', args.max_std_rate)
    print('min_act_size\t\t', args.min_act_size)
    print('act_alpha\t\t', args.act_alpha)
    print('act_sum_num\t\t', args.act_sum_num)
    print('act_clu_rate\t\t', args.act_clu_rate)
    print('max_clu_size\t\t', args.max_clu_size)
    print('min_ood_act\t\t', args.min_ood_act)
    print('center_mom\t\t', args.center_mom)
    print('\n')
    print('--- inference parameters ---')
    print('inf_alpha_v\t\t', args.inf_alpha_v)
    print('inf_alpha_acc\t\t', args.inf_alpha_acc)
    print('explore_width\t\t', args.explore_width)
    print('num_objs\t\t', args.num_objs)
    print('obj_act_num\t\t', args.obj_act_num)
    print('min_conf\t\t', args.min_conf)
    print('inf_obj_temp\t\t', args.inf_obj_temp)
    print('inf_max_depth\t\t', args.inf_max_depth)
    print('depth_exp\t\t', args.depth_exp)
    print('exp_cand\t\t', args.exp_cand)
    print('eval_cand\t\t', args.eval_cand)
    print('max_path_exp\t\t', args.max_path_exp)
    print('inf_cond_prob\t\t', args.inf_cond_prob)
    print('balance_expand\t\t', args.balance_expand)
    print('update_prior\t\t', args.update_prior)
    print('rand_slt\t\t', args.rand_slt)
    print('\n')

    main(opts=args)
