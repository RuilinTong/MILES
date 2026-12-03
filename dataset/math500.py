# -*-coding:utf8-*-

from dataset.base_evaluator import Evaluator
from dataset import data_utils
from dataset import parser
from prm800k_grading import grader as prm_grader


class MATHEvaluator(Evaluator):
    def __init__(self, answer_markers) -> None:
        super().__init__(answer_markers=answer_markers)

    def check_answers_equiv(self, answer_a: str, answer_b: str):
        res = prm_grader.grade_answer(given_answer=answer_a, ground_truth=answer_b)
        return res

    def extract_answer_from_gold_solution(self, data_item):
        solution, answer = parser.parse_ground_truth(example=data_item, data_name='math')
        return answer

    def extract_answer(self, completion):
        # consider cases where multiple answer mark appears.
        if '\\boxed{' in completion:
            ans_1 = completion.split('\\boxed{')[1]
            if '}' in ans_1:
                ans = ans_1.rsplit('}', 1)[0]
            else:
                ans = ans_1
            return ans
        else:
            return None


def load_test_set(test_file):
    test_data = data_utils.read_json(test_file)
    return test_data


# TODO: generation parameters for tree search
