"""Regression tests for leakage, physical rules, splitting and label isolation."""
import unittest
import numpy as np
import pandas as pd
from sdss_classifier.data import PHOTO_COLUMNS, CLASSES, unique_objects
from sdss_classifier.features import clean_observations, make_features, ObservationPreprocessor
from sdss_classifier.experiment import outer_split


def fixture(n=90):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({c: rng.uniform(1, 3, n) for c in PHOTO_COLUMNS})
    for c in [c for c in frame if c.startswith("expAB")]:
        frame[c] = rng.uniform(0.1, 1, n)
    frame["redshift"] = rng.uniform(-0.001, 1, n)
    frame["class"] = [CLASSES[i % 3] for i in range(n)]
    frame["object_key"] = [str(i) for i in range(n)]
    return frame


class IntegrityTests(unittest.TestCase):
    def test_negative_observations_are_not_missing(self):
        data = fixture()
        data.loc[0, "petroFlux_r"] = -5000
        data.loc[0, "redshift"] = -0.002
        data.loc[1, "petroFlux_r"] = -9999
        cleaned = clean_observations(data)
        self.assertEqual(cleaned.loc[0, "petroFlux_r"], -5000)
        self.assertEqual(cleaned.loc[0, "redshift"], -0.002)
        self.assertTrue(np.isnan(cleaned.loc[1, "petroFlux_r"]))
        self.assertTrue(np.isfinite(make_features(data).loc[0]).all())

    def test_validation_does_not_change_training_statistics(self):
        train, validation = fixture(), fixture()
        pre = ObservationPreprocessor().fit(train)
        center, limits = pre.center_.copy(), pre.upper_.copy()
        before = pre.transform(train)
        validation.loc[:, "u"] = 1e9
        validation.loc[:, "g"] = -9999
        result = pre.transform(validation)
        self.assertTrue(np.isfinite(result).all())
        pd.testing.assert_series_equal(center, pre.center_)
        pd.testing.assert_series_equal(limits, pre.upper_)
        np.testing.assert_array_equal(before, pre.transform(train))
        self.assertEqual(pre.fitted_rows_, len(train))

    def test_labels_ids_and_sky_coordinates_cannot_enter_features(self):
        data = fixture()
        reference = make_features(data).to_numpy()
        data["class"] = "SECRET"
        for c in ["objid", "specobjid", "plate", "mjd", "ra", "dec", "external_class"]:
            data[c] = np.arange(len(data)) * 100
        np.testing.assert_array_equal(reference, make_features(data).to_numpy())
        self.assertNotIn("redshift", make_features(data, include_redshift=False))
        self.assertEqual(make_features(data).shape[1], 49)
        self.assertEqual(make_features(data, engineered=False).shape[1], 31)

    def test_missing_required_feature_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "Missing model inputs"):
            make_features(fixture().drop(columns="u"))

    def test_repeated_object_is_removed_before_random_split(self):
        original = fixture()
        data = pd.concat([original, original.iloc[[0]]], ignore_index=True)
        cleaned = unique_objects(data)
        self.assertEqual(len(cleaned), 90)
        a, b = outer_split(cleaned, 42)
        self.assertEqual(len(b), 9)
        self.assertFalse(set(cleaned.iloc[a].object_key) & set(cleaned.iloc[b].object_key))
        a2, b2 = outer_split(cleaned, 42)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)

    def test_duplicate_split_is_rejected_even_if_caller_skips_dedup(self):
        data = fixture()
        data["object_key"] = "same-object"
        with self.assertRaisesRegex(ValueError, "Same sky object"):
            outer_split(data, 42)


if __name__ == "__main__":
    unittest.main()
