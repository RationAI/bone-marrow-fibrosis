import unittest
from pathlib import Path
from io import StringIO
from unittest.mock import patch, Mock
from preprocessing.masks.fibres_batch import aggregate_slide, read_slide_paths, validate_selection, log_batch


class BatchFeaturesTest(unittest.TestCase):
    def test_text_paths_with_blank_lines_and_comments(self):
        with patch.object(Path, 'open', return_value=StringIO('# training\n\n /data/a.mrxs \n/data/b.mrxs\n')):
            self.assertEqual(read_slide_paths('train.txt'), ['/data/a.mrxs', '/data/b.mrxs'])

    def test_text_duplicates_and_empty_selection_fail(self):
        for text in ('# no slides\n', '/data/a.mrxs\n/data/a.mrxs\n'):
            with patch.object(Path, 'open', return_value=StringIO(text)):
                with self.assertRaises(ValueError):
                    read_slide_paths('train.txt')

    def test_parent_run_receives_tables_and_progress(self):
        tracker = Mock()
        manifest = {"slides": [{"status": "complete"}, {"status": "failed"}, {"status": "pending"}]}
        with patch.object(Path, 'is_file', return_value=True):
            log_batch(tracker, Path('batch'), manifest)
        self.assertEqual(tracker.log_artifact.call_count, 5)
        self.assertIn('slide_features.csv', str(tracker.log_artifact.call_args_list))
        tracker.log_metrics.assert_called_once_with({"slides_complete": 1,
            "slides_failed": 1, "slides_pending": 1, "slides_running": 0})

    def test_selection_uses_path_despite_malformed_label_columns(self):
        with patch.object(Path, 'open', return_value=StringIO('slide_path,case_id\n/data/KD116_MF1.mrxs,False,KD116\n')):
            with self.assertWarns(UserWarning):
                self.assertEqual(read_slide_paths('train.csv'), ['/data/KD116_MF1.mrxs'])

    def test_missing_ambiguous_or_tileless_requested_slide_fails(self):
        records = [{'id': 1, 'path': '/train.mrxs'}, {'id': 2, 'path': '/test.mrxs'}]
        validate_selection(records, {1}, ['/train.mrxs'])
        for requested, tile_ids, metadata in [(['/missing.mrxs'], {1}, records),
                (['/train.mrxs'], {2}, records),
                (['/train.mrxs'], {1}, records + [records[0]])]:
            with self.subTest(requested=requested, tile_ids=tile_ids), self.assertRaises(ValueError):
                validate_selection(metadata, tile_ids, requested)

    def test_duplicate_or_empty_csv_fails(self):
        for text in ('slide_path\n', 'slide_path\n/a.mrxs\n/a.mrxs\n'):
            with patch.object(Path, 'open', return_value=StringIO(text)):
                with self.assertRaises(ValueError):
                    read_slide_paths('train.csv')

    def test_weighted_ratio_and_tile_summaries(self):
        rows = [dict(valid_tissue_area_um2=area, fiber_ratio=ratio,
                     skeleton_length=length, intersections=1,
                     max_component_size=9, median_component_size=3)
                for area, ratio, length in [(1, .1, 10), (3, .9, 20)]]
        result = aggregate_slide(rows)
        self.assertAlmostEqual(result['tile_area_weighted_fiber_ratio'], .7)
        self.assertAlmostEqual(result['fiber_ratio_mean'], .5)
        self.assertEqual(result['skeleton_length_median'], 15)
        self.assertEqual(result['valid_tiles'], 2)

    def test_no_data_is_not_reported_as_zero_fibrosis(self):
        with self.assertRaises(ValueError):
            aggregate_slide([])


if __name__ == '__main__':
    unittest.main()
