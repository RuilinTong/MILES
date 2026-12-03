# -*-coding:utf8-*-


class Evaluator(object):
    def __init__(self, answer_markers):
        self.answer_markers = answer_markers

    def validate_completion(self, completion: str) -> bool:
        flg_valid = True
        for ai in self.answer_markers:
            if ai.lower() not in completion.lower():
                flg_valid = False
        return flg_valid

    def check_answers_equiv(self, answer_a: str, answer_b: str):
        raise NotImplementedError

    def extract_answer_from_gold_solution(self, solution: str) -> str:
        raise NotImplementedError

    def extract_answer(self, completion: str) -> str:
        raise NotImplementedError
