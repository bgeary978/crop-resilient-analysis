import unittest
import numpy as np
import pandas as pd

from random_forest import make_classes, safe_auc, score_all, md_table


class TestRandomForestHelpers(unittest.TestCase):

    def test_make_classes_assigns_correct_classes(self):
        values = np.array([-6, -5, -4.9, 0, 4.9, 5, 6])

        expected = np.array([
            "Low", "Low", "Normal", "Normal",
            "Normal", "High", "High"
        ])

        np.testing.assert_array_equal(make_classes(values), expected)

    def test_safe_auc_calculates_auc_for_present_classes(self):
        y_true = np.array(["Low", "Low", "High", "High"])

        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
            [0.05, 0.1, 0.85]
        ])

        result = safe_auc(
            y_true, probabilities, ["Low", "Normal", "High"]
        )

        self.assertAlmostEqual(result, 1.0)

    def test_safe_auc_returns_nan_when_only_one_class_exists(self):
        y_true = np.array(["Low", "Low", "Low"])

        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1]
        ])

        result = safe_auc(
            y_true, probabilities, ["Low", "Normal", "High"]
        )

        self.assertTrue(np.isnan(result))

    def test_score_all_calculates_perfect_predictions(self):
        y_true = np.array(["Low", "High"])
        y_pred = np.array(["Low", "High"])

        probabilities = np.array([
            [0.9, 0.05, 0.05],
            [0.05, 0.05, 0.9]
        ])

        scores = score_all(
            y_true, y_pred, probabilities,
            ["Low", "Normal", "High"]
        )

        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["f1"], 1.0)
        self.assertAlmostEqual(scores["auc"], 1.0)

    def test_md_table_formats_dataframe(self):
        dataframe = pd.DataFrame({
            "Crop": ["Wheat"],
            "Accuracy": [0.9567]
        })

        expected = (
            "| Crop | Accuracy |\n"
            "|---|---|\n"
            "| Wheat | 0.957 |"
        )

        self.assertEqual(md_table(dataframe), expected)

    def test_ci_failure_demo(self):
        self.assertEqual(1, 2)


if __name__ == "__main__":
    unittest.main()
