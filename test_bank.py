"""Fast unit tests, including edge cases absent in the numeric-only proxy.

Paper
    Md Al-Imran, Eftekhar Hossain Ayon, Md Rashedul Islam, Fuad Mahmud, Sharmin Akter,
    Md Khorshed Alam, Md Tarek Hasan, Sadia Afrin, Jannatul Ferdous Shorna and
    Md Munna Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
    Detection Systems", The American Journal of Engineering and Technology
    (ISSN 2689-0984), vol. 6, no. 11, pp. 20-32, 2024.
    https://doi.org/10.37547/tajet/Volume06Issue11-04
Paper sections
    Not a section of the paper. Unit tests for the pipeline.
"""

import unittest
import numpy as np
import pandas as pd
import torch
from run import metrics
from neural import Network
from report import paper_checks, implied
from transactions import Features, histories, splits, balance


class Integrity(unittest.TestCase):
    def test_strict_majority(self):
        from run import forest_score
        from types import SimpleNamespace

        a = SimpleNamespace(predict=lambda x: np.array([0.0, 1.0, 0.0]))
        b = SimpleNamespace(predict=lambda x: np.array([1.0, 1.0, 0.0]))
        votes = forest_score(SimpleNamespace(estimators_=[a, b]), np.zeros((3, 1)))
        np.testing.assert_array_equal(votes, [0.5, 1.0, 0.0])
        labels = np.array([0, 1, 0])
        self.assertEqual(metrics(labels, votes, strict=True)["fp"], 0)
        self.assertEqual(metrics(labels, votes)["fp"], 1)

    def test_operating_points(self):
        from development import choices

        y = np.array([0, 1, 1, 0, 0])
        s = np.array([0.99, 0.95, 0.90, 0.5, 0.5])
        selected = choices(y, s)
        self.assertIsNone(selected["joint"])
        self.assertIsNone(selected["p872"])
        self.assertEqual(selected["r847"], 0.90)
        self.assertEqual(selected["f1"], 0.90)
        # Scores tied at the cutoff must be accepted or rejected together.
        self.assertIsNone(choices(y, np.ones(5))["fpr005"])

    def test_stream_ties(self):
        df = pd.DataFrame({"time": pd.to_datetime([0, 0, 1, 1, 2], unit="s")})
        h = histories(df, 3)
        np.testing.assert_array_equal(
            h, [[-1, -1, 0], [-1, -1, 1], [0, 1, 2], [0, 1, 3], [2, 3, 4]]
        )
        with self.assertRaises(ValueError):
            histories(df.iloc[::-1], 2)

    def test_account_isolation(self):
        df = pd.DataFrame(
            dict(
                account=["a", "b", "a", "b", "a", "a"],
                time=pd.to_datetime([0, 1, 2, 2, 2, 3], unit="s"),
            )
        )
        h = histories(df, 3)
        np.testing.assert_array_equal(
            h, [[-1, -1, 0], [-1, -1, 1], [-1, 0, 2], [-1, 1, 3], [-1, 0, 4], [2, 4, 5]]
        )
        np.testing.assert_array_equal(histories(df, 1).ravel(), np.arange(6))

    def test_no_time_group_split(self):
        df = pd.DataFrame(dict(time=pd.to_datetime(np.arange(103) // 5, unit="s")))
        for a, b in splits(df):
            self.assertLess(df.time[a - 1], df.time[a])
            self.assertLessEqual(b, len(df))

    def test_preprocessing_scope_and_schema(self):
        train = pd.DataFrame(
            dict(
                amount=[1.0, np.nan, 3, 4],
                age=[1.0, np.nan, 3, 4],
                latitude=[np.nan] * 3 + [2],
                merchant_category=["g", "a", None, "a"],
                status=["low", "medium", "high", None],
                transaction_type=[None, None, "b", "a"],
            )
        )
        pre = Features().fit(train)
        self.assertEqual(pre.keep, ["amount"])
        self.assertEqual(pre.drop, ["latitude"])
        self.assertIn("transaction_type", pre.cat)
        self.assertEqual(pre.medians.amount, 3)
        self.assertEqual(pre.modes["merchant_category"], "a")
        extra = train.iloc[:1].copy()
        extra.loc[0, ["merchant_category", "amount"]] = ["unseen", 50000]
        x = pre.transform(extra)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(pre.scale.data_max_[0], 4)
        np.testing.assert_array_equal(pre.transform(train)[:3, -1], [0, 1, 2])
        self.assertFalse(pre.encode(train)[-1].any())

    def test_balance_no_future(self):
        h = histories(pd.DataFrame(dict(time=pd.date_range("2020", periods=40))), 3)
        x = np.random.default_rng(1).normal(size=(41, 2)).astype("f4")
        x[-1] = 0
        y = np.array([1, 0, 1, 0, 1] + [0] * 25)
        w, t, sel = balance(x, h, y, 42)
        self.assertEqual(w.shape, (12, 3, 2))
        self.assertTrue(max(sel) < 30)
        np.testing.assert_array_equal(np.bincount(t), [6, 6])
        x[30:40] += 999
        np.testing.assert_array_equal(w, balance(x, h, y, 42)[0])
        h[0, 0] = 35
        with self.assertRaises(ValueError):
            balance(x, h, y, 42)

    def test_metrics_positive_class(self):
        result = metrics(np.array([1, 1, 0, 0, 0]), np.array([0.9, 0.3, 0.5, 0.1, 0.2]))
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["fpr"], 1 / 3)
        self.assertEqual(result["tp"], 1)
        self.assertAlmostEqual(result["auc"], 5 / 6)
        with self.assertRaises(ValueError):
            metrics(np.array([0, 1]), np.array([0, np.nan]))

    def test_claim_algebra(self):
        self.assertTrue(np.allclose(implied(0.8, 0.5, 0.5), (0.2, 0.125, 0.5)))
        df = paper_checks().sort_values("prevalence")
        self.assertTrue(
            np.all(df.prevalence_high.values[:-1] < df.prevalence_low.values[1:])
        )
        self.assertGreater(df.loc["LSTM", "fpr_low"], 0.0055)

    def test_network_shape(self):
        torch.set_num_threads(2)
        model = Network(4)
        self.assertEqual((model.lstm.hidden_size, model.lstm.num_layers), (128, 2))
        self.assertEqual((model.lstm.dropout, model.head[0].p), (0.3, 0.3))
        self.assertEqual(model.head[1].out_features, 64)
        model.eval()
        self.assertEqual(model(torch.zeros(2, 8, 4)).shape, (2,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
