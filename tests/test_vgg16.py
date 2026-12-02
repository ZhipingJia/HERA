"""Convolution pipeline tests."""

import unittest

from hera.experiments.vgg16 import convolution_pipeline_completion


class VGG16PipelineTests(unittest.TestCase):
    def test_window_readiness_affects_pipeline(self):
        self.assertEqual(convolution_pipeline_completion(1, 1, [2.0, 3.0]), 5.0)
        self.assertEqual(convolution_pipeline_completion(2, 2, [1.0]), 4.0)
        self.assertEqual(convolution_pipeline_completion(2, 2, [1.0, 1.0]), 8.0)
        with self.assertRaises(ValueError):
            convolution_pipeline_completion(0, 2, [1.0])


if __name__ == "__main__":
    unittest.main()
