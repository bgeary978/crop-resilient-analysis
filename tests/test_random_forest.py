import unittest
import numpy as np
import pandas as pd
import os
import tempfile
import matplotlib.pyplot as plt

from random_forest import (
    make_classes,
    safe_auc,
    score_all,
    md_table,
    save,
    cm_figure,
    load_and_prepare_data,
    split_by_year,
    summarise_cv_results,
    analyse_model_performance,
    build_report_summary
)


class TestRandomForestHelpers(unittest.TestCase):

    def test_make_classes_assigns_correct_classes(self):
        values = np.array([-6, -5, -4.9, 0, 4.9, 5, 6])

        expected = np.array([
            "Low", "Low", "Normal", "Normal",
            "Normal", "High", "High"
        ])

        np.testing.assert_array_equal(make_classes(values), expected)

    def test_make_classes_handles_threshold_boundaries(self):
        values = np.array([-5.1, -5.0, -4.9, 4.9, 5.0, 5.1])

        expected = np.array([
            "Low", "Low", "Normal",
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

    def test_save_creates_image_file(self):
        fig = plt.figure()

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test_chart.png")

            save(fig, file_path)

            self.assertTrue(os.path.exists(file_path))

    def test_cm_figure_returns_correct_confusion_matrix(self):
        y_true = np.array(["Low", "Low", "High", "High"])
        y_pred = np.array(["Low", "High", "High", "High"])

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "confusion_matrix.png")

            result = cm_figure(
                y_true, y_pred, "Test Confusion Matrix", file_path
            )

            expected = np.array([
                [1, 0, 1],
                [0, 0, 0],
                [0, 0, 2]
            ])

            np.testing.assert_array_equal(result, expected)
            self.assertTrue(os.path.exists(file_path))

    def test_safe_auc_returns_nan_when_no_model_classes_are_present(self):
        y_true = np.array(["Unknown", "Unknown"])

        probabilities = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1]
        ])

        result = safe_auc(
            y_true, probabilities, ["Low", "Normal", "High"]
        )

        self.assertTrue(np.isnan(result))

    def test_score_all_handles_classes_never_predicted(self):
        y_true = np.array(["Low", "Normal", "High"])
        y_pred = np.array(["Low", "Low", "Low"])

        probabilities = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.6, 0.2, 0.2]
        ])

        scores = score_all(
            y_true, y_pred, probabilities,
            ["Low", "Normal", "High"]
        )

        self.assertAlmostEqual(scores["accuracy"], 1 / 3)
        self.assertAlmostEqual(scores["precision"], 1 / 9)
        self.assertAlmostEqual(scores["recall"], 1 / 3)
        self.assertAlmostEqual(scores["f1"], 1 / 6)

    def test_score_all_calculates_imperfect_predictions(self):
        y_true = np.array(["Low", "Low", "High", "High"])
        y_pred = np.array(["Low", "High", "Low", "High"])

        probabilities = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8]
        ])

        scores = score_all(
            y_true, y_pred, probabilities,
            ["Low", "Normal", "High"]
        )

        self.assertAlmostEqual(scores["accuracy"], 0.5)
        self.assertAlmostEqual(scores["precision"], 0.5)
        self.assertAlmostEqual(scores["recall"], 0.5)
        self.assertAlmostEqual(scores["f1"], 0.5)
        self.assertAlmostEqual(scores["auc"], 0.5)

    def test_md_table_formats_mixed_data_types(self):
        dataframe = pd.DataFrame({
            "Crop": ["Wheat"],
            "Count": [12],
            "Accuracy": [0.9567]
        })

        expected = (
            "| Crop | Count | Accuracy |\n"
            "|---|---|---|\n"
            "| Wheat | 12 | 0.957 |"
        )

        self.assertEqual(md_table(dataframe), expected)

    def test_prepare_data_and_year_split_integration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_path = os.path.join(temp_dir, "test_dataset.csv")

            # Create a small input dataset covering eight years.
            raw = pd.DataFrame({
                "year": list(range(2009, 2017)),
                "temperature": [10, 11, 12, 13, 14, 15, 16, 17],
                "yield_dev_pct": [-6, -5, -4, 0, 4, 5, 6, 0]
            })

            raw.to_csv(data_path, index=False)

            # Create the matching year-group file.
            pd.DataFrame({
                "year": list(range(2009, 2017))
            }).to_csv(
                data_path.replace(".csv", "_groups.csv"),
                index=False
            )

            # Load and prepare the data.
            df, years, X, y, features, final_path = (
                load_and_prepare_data(data_path)
            )

            # Check that the prepared data is correct.
            self.assertEqual(len(df), 8)
            self.assertEqual(features, ["year", "temperature"])
            self.assertEqual(
                list(y),
                ["Low", "Low", "Normal", "Normal",
                 "Normal", "High", "High", "Normal"]
            )

            # Check that both prepared output files were created.
            self.assertTrue(os.path.exists(final_path))
            self.assertTrue(
                os.path.exists(
                    final_path.replace(".csv", "_groups.csv")
                )
            )

            # Split the prepared data into training and testing sets.
            Xtr, ytr, gtr, Xte, yte, all_years, test_years = (
                split_by_year(X, y, years)
            )

            # Check that the latest four years are reserved for testing.
            self.assertEqual(test_years, [2013, 2014, 2015, 2016])
            self.assertEqual(list(gtr), [2009, 2010, 2011, 2012])
            self.assertEqual(len(Xtr), 4)
            self.assertEqual(len(Xte), 4)
            self.assertEqual(len(ytr), 4)
            self.assertEqual(len(yte), 4)

    
    def test_summarise_cv_results_returns_correct_columns(self):
        folds = [
            {
                "fold": 1, "held_out_years": "2020", "n_rows": 10,
                "train_accuracy": 0.8, "accuracy": 0.7,
                "precision": 0.6, "recall": 0.7, "f1": 0.65, "auc": 0.75
            },
            {
                "fold": 2, "held_out_years": "2021", "n_rows": 12,
                "train_accuracy": 0.9, "accuracy": 0.8,
                "precision": 0.7, "recall": 0.8, "f1": 0.75, "auc": 0.85
            }
        ]

        cv, cv_results, cv_mean = summarise_cv_results(folds)

        self.assertIn("val_accuracy", cv.columns)
        self.assertEqual(len(cv), 2)
        self.assertEqual(len(cv_results), 4)
        self.assertIn("mean", cv_results["fold"].values)
        self.assertIn("std", cv_results["fold"].values)

    def test_summarise_cv_results_calculates_means(self):
        folds = [
            {
                "fold": 1, "held_out_years": "2020", "n_rows": 10,
                "train_accuracy": 0.8, "accuracy": 0.6,
                "precision": 0.5, "recall": 0.6, "f1": 0.55, "auc": 0.7
            },
            {
                "fold": 2, "held_out_years": "2021", "n_rows": 10,
                "train_accuracy": 0.9, "accuracy": 0.8,
                "precision": 0.7, "recall": 0.8, "f1": 0.75, "auc": 0.9
            }
        ]

        cv, cv_results, cv_mean = summarise_cv_results(folds)

        self.assertAlmostEqual(cv_mean["accuracy"], 0.7)
        self.assertAlmostEqual(cv_mean["precision"], 0.6)
        self.assertAlmostEqual(cv_mean["recall"], 0.7)
        self.assertAlmostEqual(cv_mean["f1"], 0.65)
        self.assertAlmostEqual(cv_mean["auc"], 0.8)

    def test_summarise_cv_results_calculates_summary_rows(self):
        folds = [
            {
                "fold": 1, "held_out_years": "2020", "n_rows": 10,
                "train_accuracy": 0.8, "accuracy": 0.6,
                "precision": 0.5, "recall": 0.6, "f1": 0.55, "auc": 0.7
            },
            {
                "fold": 2, "held_out_years": "2021", "n_rows": 20,
                "train_accuracy": 0.9, "accuracy": 0.8,
                "precision": 0.7, "recall": 0.8, "f1": 0.75, "auc": 0.9
            }
        ]

        cv, cv_results, cv_mean = summarise_cv_results(folds)

        mean_row = cv_results[cv_results["fold"] == "mean"].iloc[0]
        std_row = cv_results[cv_results["fold"] == "std"].iloc[0]

        self.assertEqual(mean_row["n_rows"], 30)
        self.assertAlmostEqual(mean_row["val_accuracy"], 0.7)
        self.assertAlmostEqual(std_row["val_accuracy"], np.std([0.6, 0.8], ddof=1))

    
    def test_analyse_model_performance_detects_overfitting(self):
        m_train = {"accuracy": 0.9}
        cv_mean = {"accuracy": 0.6}
        m_test = {"accuracy": 0.55}

        fit, beat_txt = analyse_model_performance(
            m_train, cv_mean, m_test, 0.4
        )

        self.assertIn("Overfitting", fit)
        self.assertIn("15.0 percentage points", beat_txt)

    def test_analyse_model_performance_detects_underfitting(self):
        m_train = {"accuracy": 0.4}
        cv_mean = {"accuracy": 0.38}
        m_test = {"accuracy": 0.37}

        fit, beat_txt = analyse_model_performance(
            m_train, cv_mean, m_test, 0.4
        )

        self.assertIn("Underfitting", fit)

    def test_analyse_model_performance_detects_balanced_model(self):
        m_train = {"accuracy": 0.75}
        cv_mean = {"accuracy": 0.72}
        m_test = {"accuracy": 0.70}

        fit, beat_txt = analyse_model_performance(
            m_train, cv_mean, m_test, 0.4
        )

        self.assertIn("Reasonably balanced", fit)

    def test_analyse_model_performance_handles_negative_baseline_difference(self):
        m_train = {"accuracy": 0.7}
        cv_mean = {"accuracy": 0.68}
        m_test = {"accuracy": 0.3}

        fit, beat_txt = analyse_model_performance(
            m_train, cv_mean, m_test, 0.4
        )

        self.assertIn("-10.0 percentage points", beat_txt)

    def test_build_report_summary_returns_performance_analysis(self):
        m_train = {"accuracy": 0.9}
        cv_mean = {"accuracy": 0.6}
        m_test = {"accuracy": 0.55}

        fit, beat_txt, summary = build_report_summary(
            m_train, cv_mean, m_test, 0.4,
            [2009, 2025], [2022, 2025], 100, 20, {}
        )

        self.assertIn("Overfitting", fit)
        self.assertIn("15.0 percentage points", beat_txt)

    def test_build_report_summary_creates_three_summary_rows(self):
        m_train = {"accuracy": 0.9}
        cv_mean = {"accuracy": 0.7}
        m_test = {"accuracy": 0.65}

        fit, beat_txt, summary = build_report_summary(
            m_train, cv_mean, m_test, 0.4,
            [2009, 2025], [2022, 2025], 100, 20, {}
        )

        self.assertEqual(len(summary), 3)
        self.assertIn("train", summary.index)
        self.assertIn("cv_10fold_mean", summary.index)
        self.assertIn("test_2022_2025", summary.index)

    def test_build_report_summary_preserves_accuracy_values(self):
        m_train = {"accuracy": 0.9}
        cv_mean = {"accuracy": 0.7}
        m_test = {"accuracy": 0.65}

        fit, beat_txt, summary = build_report_summary(
            m_train, cv_mean, m_test, 0.4,
            [2009, 2025], [2022, 2025], 100, 20, {}
        )

        self.assertAlmostEqual(summary.loc["train", "accuracy"], 0.9)
        self.assertAlmostEqual(summary.loc["cv_10fold_mean", "accuracy"], 0.7)
        self.assertAlmostEqual(summary.loc["test_2022_2025", "accuracy"], 0.65)

    def test_data_preparation_creates_files_and_split_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_path = os.path.join(temp_dir, "dataset.csv")

            # Create a small dataset spanning five years.
            raw_data = pd.DataFrame({
                "year": [2018, 2019, 2020, 2021, 2022],
                "temperature": [10, 12, 14, 16, 18],
                "yield_dev_pct": [-20, -5, 0, 5, 20]
            })

            raw_data.to_csv(data_path, index=False)

            pd.Series(
                [2018, 2019, 2020, 2021, 2022],
                name="year"
            ).to_csv(
                os.path.join(temp_dir, "dataset_groups.csv"),
                index=False
            )

            # Prepare the data and check the generated files.
            df, years, X, y, features, final_path = (
                load_and_prepare_data(data_path)
            )

            groups_path = final_path.replace(".csv", "_groups.csv")

            self.assertTrue(os.path.exists(final_path))
            self.assertTrue(os.path.exists(groups_path))
            self.assertEqual(len(df), 5)
            self.assertIn("yield_class", df.columns)
            self.assertNotIn("yield_dev_pct", df.columns)

            # Check that the prepared data can be split by year.
            Xtr, ytr, gtr, Xte, yte, all_years, test_years = (
                split_by_year(X, y, years)
            )

            self.assertEqual(len(Xtr) + len(Xte), 5)
            self.assertEqual(len(Xte), 4)
            self.assertEqual(list(test_years), [2019, 2020, 2021, 2022])
            self.assertEqual(len(gtr), len(Xtr))
            self.assertEqual(len(ytr), len(Xtr))
            self.assertEqual(len(yte), len(Xte))


if __name__ == "__main__":
    unittest.main()
