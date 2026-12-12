"""Model-independent regressions for the historical-circular notebook."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'notebooks' / 'FinSight_Finish.py'
spec = importlib.util.spec_from_file_location('finsight_notebook', SCRIPT)
notebook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notebook)


class NotebookEvidenceTests(unittest.TestCase):
    def test_extracts_from_context_even_if_question_logits_are_higher(self):
        owners = [None, 0, None, 1, 1, 1, 1, None]
        offsets = [(0, 0), (0, 7), (0, 0), (0, 6), (7, 12), (13, 17), (17, 18), (0, 0)]
        span = notebook.best_qa_span(
            'Within three days.', owners, offsets,
            [0, 90, 0, 0, 10, 0, 0, 0], [0, 90, 0, 0, 0, 12, 0, 0],
        )
        self.assertEqual(span, dict(start=7, end=17, answer='three days', margin=22.0))

    def test_invalid_logits_or_missing_context_produce_no_span(self):
        self.assertIsNone(notebook.best_qa_span(
            'abc', [None, None], [(0, 0)] * 2, [0, 0], [0, 0],
        ))
        self.assertIsNone(notebook.best_qa_span(
            'abc', [None, 1], [(0, 0), (0, 3)], [0, np.nan], [0, 1],
        ))

    def test_extractors_cannot_exceed_span_length_limit(self):
        text = 'a' * 46
        owners = [None] + [1] * 46
        offsets = [(0, 0)] + [(i, i + 1) for i in range(46)]
        start, end = np.zeros(47), np.zeros(47)
        start[1], end[-1] = 99., 100.
        result = notebook.best_qa_span(text, owners, offsets, start, end)
        self.assertLessEqual(len(result['answer']), 45)
        self.assertLess(result['margin'], 199)


if __name__ == '__main__':
    unittest.main()
