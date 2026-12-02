"""PrivateLoRA reference-request accounting tests."""

import unittest

from hera.experiments.privatelora import mobile_cost, reference_request_cost


class PrivateLoRAReferenceTests(unittest.TestCase):
    def test_first_generated_token_does_not_add_decode_call(self):
        first = reference_request_cost(28, 1, 7, 1)
        second = reference_request_cost(28, 2, 7, 1)
        decode = reference_request_cost(1, 1, 1, 1)
        for key in first:
            self.assertAlmostEqual(second[key] - first[key], decode[key], places=15)
        with self.assertRaises(ValueError):
            reference_request_cost(28, 0, 7, 1)
        with self.assertRaises(ValueError):
            mobile_cost(1, "invalid")


if __name__ == "__main__":
    unittest.main()
