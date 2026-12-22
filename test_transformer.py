"""Small offline checks. Synthetic strings test execution only."""

import unittest

import pandas as pd

from compare_transformer import (
    LABELS,
    LENGTH,
    compare,
    encode,
    split_reviews,
    vocabulary,
)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            [
                {"CleanText": f"{term} sample number {i}", "Sentiment": label}
                for label, term in zip(LABELS, ["bad", "okay", "good"])
                for i in range(30)
            ]
        )

    def test_padding_unknowns_and_truncation(self):
        vocab = vocabulary(["common words", "words"])
        row = encode(["common unseen"], vocab)[0]
        self.assertEqual([vocab["common"], 1, 0], row[:3].tolist())
        self.assertEqual((1, LENGTH), encode(["words " * 1000], vocab).shape)

    def test_disjoint_stratified_samples(self):
        train, test = split_reviews(self.data, 60)
        self.assertEqual((48, 12), (len(train), len(test)))
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual(set(LABELS), set(test.Sentiment))

    def test_train_and_evaluate_both_models(self):
        report = compare(self.data, epochs=1)
        self.assertEqual(report["test_rows"], 18)
        for name in ("tfidf_linear_svm", "transformer_from_scratch"):
            self.assertTrue(0 <= report[name]["macro_f1"] <= 1)
            self.assertEqual(set(LABELS), set(report[name]["recall_by_class"]))
