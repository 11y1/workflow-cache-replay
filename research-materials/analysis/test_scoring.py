"""Regression cases that distinguish downstream agreement from a valid delivery."""

import unittest

import numpy as np

from score_deliveries import Reference, score_payload


class DeliveryScoringTests(unittest.TestCase):
    def setUp(self):
        values = np.array([1., -2., 3., -1., 2.])
        self.spec = {"parameters": {"cutoff": 600}, "inputs": {"x": "source-id"},
                     "tolerances": {"single": 1e-5, "double": 1e-10}}
        self.ref = Reference("example", self.spec, values,
                             float(np.sqrt(np.mean(values ** 2))), float(np.mean(values)))
        self.value = {"length": 5, "rms": self.ref.rms, "mean_real": self.ref.mean_real}
        self.invocation = dict(parameters={"cutoff": 600}, inputs={"x": "source-id"},
                               method="fft", precision="single")
        self.array = np.pad(values, (0, 2)).astype(np.complex64)

    def score(self):
        return score_payload(self.ref, self.invocation, self.array, self.value)

    def test_valid_fft_accepts_permitted_roundoff(self):
        self.array[0] += 1e-6
        self.assertEqual(self.score()["meets_request"], 1)

    def test_wrong_cutoff_has_same_values_and_fails_binding(self):
        self.invocation["parameters"]["cutoff"] += 1
        row = self.score()
        self.assertEqual((row["array_tolerance_pass"], row["consumer_summary_pass"],
                          row["binding_pass"], row["meets_request"]), (1, 1, 0, 0))

    def test_nonzero_padding_cannot_hide_behind_consumer_summary(self):
        self.array[-1] = 0.1
        row = self.score()
        self.assertEqual((row["receipt_matches_array"], row["consumer_summary_pass"],
                          row["array_tolerance_pass"], row["meets_request"]), (1, 1, 0, 0))

    def test_wrong_storage_length_fails_even_if_padding_is_zero(self):
        self.array = self.array[:6]
        self.assertEqual((self.score()["layout_pass"], self.score()["meets_request"]), (0, 0))

    def test_unrelated_receipt_cannot_certify_a_valid_array(self):
        self.value["rms"] += 0.4
        self.assertEqual((self.score()["receipt_matches_array"], self.score()["meets_request"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
