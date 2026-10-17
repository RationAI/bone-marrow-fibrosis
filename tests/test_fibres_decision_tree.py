import unittest
from unittest.mock import patch
from io import StringIO
from pathlib import Path
from postprocessing.fibres_decision_tree import label_from_stem, load_training_data, FEATURES


class TrainingDataTest(unittest.TestCase):
    def test_ranges_are_distinct_classes(self):
        self.assertEqual(label_from_stem('KD115_MF2-MF3'), 'MF2-MF3')
        self.assertEqual(label_from_stem('KD91_MF0-MF1'), 'MF0-MF1')
        self.assertEqual(label_from_stem('KD153_MF3'), 'MF3')
        for name in ('KD_MF3-MF2', 'KD_MF4', 'KD_MF2-extra'):
            with self.assertRaises(ValueError):
                label_from_stem(name)

    def test_only_numeric_features_and_train_selection(self):
        header = 'slide_stem,slide_id,x,y,level,' + ','.join(FEATURES) + '\n'
        data = header + 'KD1_MF1,a,0,0,1,0.2,10,2,8,4\nKD2_MF2-MF3,b,0,0,1,0.8,30,4,18,8\n'
        with patch.object(Path, 'read_text', return_value='/data/KD1_MF1.mrxs\n/data/KD2_MF2-MF3.mrxs\n'):
            with patch.object(Path, 'open', return_value=StringIO(data)):
                rows, X, y = load_training_data('data.csv', 'train.txt')
                self.assertEqual(y, ['MF1', 'MF2-MF3'])
                self.assertEqual(X[0], [.2, 10, 2, 8, 4])
            for invalid in (data + 'KD3_MF3,c,0,0,1,0.2,1,1,1,1\n',
                            data + data.splitlines()[1] + '\n', data.replace('0.2', 'nan')):
                with patch.object(Path, 'open', return_value=StringIO(invalid)):
                    with self.assertRaises(ValueError):
                        load_training_data('data.csv', 'train.txt')


if __name__ == '__main__':
    unittest.main()
