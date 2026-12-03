# -*-coding:utf8-*-

from dataset.base_evaluator import Evaluator
from datasets import load_dataset, load_from_disk


def load_test_set(data_path):
    dataset = load_from_disk(data_path)
    return dataset


def eval_for_exact_matching_with_no_punctuation(
    output: str, target: str
) -> bool:
    """
    Evaluate if the output is exactly the same as the target.
    """
    if output is None or target is None:
        return False
    output = remove_punctuation(output)
    output = convert_newline_to_space(output)
    if target == output:
        return True
    return False


def remove_punctuation(output: str) -> str:
    """
    Remove punctuation from the output.
    """
    markers = [",", ";", ":", ".", '"']
    for marker in markers:
        output = output.replace(marker, "")
    return output


def convert_newline_to_space(output: str) -> str:
    """
    Convert newline to space.
    """
    output = output.replace("\n", " ")
    return output


class AIMEEvaluator(Evaluator):
    def __init__(self, answer_markers) -> None:
        super().__init__(answer_markers=answer_markers)

    def check_answers_equiv(self, answer_a: str, answer_b: str):
        res = eval_for_exact_matching_with_no_punctuation(answer_a, answer_b)
        return res

    def extract_answer_from_gold_solution(self, data_item):
        return data_item['target']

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
