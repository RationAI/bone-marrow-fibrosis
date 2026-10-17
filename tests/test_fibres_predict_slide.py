import unittest
import numpy as np
from postprocessing.fibres_predict_slide import summarize, paint_tile, fibre_class_layer


class PredictionMapTest(unittest.TestCase):
    def test_class_layers_colour_only_fibres_with_a_prediction(self):
        classes = np.array([[1, 1, 2], [2, 0, 2]], dtype=np.uint8)
        fibres = np.array([[255, 0, 255], [0, 255, 255]], dtype=np.uint8)
        first = fibre_class_layer(classes, fibres, 1)
        second = fibre_class_layer(classes, fibres, 2)
        np.testing.assert_array_equal(first, [[True, False, False], [False, False, False]])
        np.testing.assert_array_equal(second, [[False, False, True], [False, False, True]])
        np.testing.assert_array_equal(first | second, (fibres > 0) & (classes > 0))
        self.assertFalse((first & second).any())

    def test_majority_keeps_ranges_and_reports_ties(self):
        result = summarize(['MF2-MF3', 'MF1', 'MF2-MF3'])
        self.assertEqual(result['predicted_label'], 'MF2-MF3')
        self.assertAlmostEqual(result['tile_fractions']['MF2-MF3'], 2/3)
        self.assertEqual(summarize(['MF1', 'MF2'])['predicted_label'], 'Tie: MF1, MF2')
        with self.assertRaises(ValueError):
            summarize([])

    def test_clipping_background_and_overlap(self):
        canvas = np.zeros((4, 5), dtype=np.uint8)
        paint_tile(canvas, -1, -1, 3, 1)
        paint_tile(canvas, 1, 1, 2, 2)
        paint_tile(canvas, 10, 10, 2, 3)
        np.testing.assert_array_equal(canvas, [[1,1,0,0,0], [1,2,2,0,0],
                                             [0,2,2,0,0], [0,0,0,0,0]])


if __name__ == '__main__':
    unittest.main()