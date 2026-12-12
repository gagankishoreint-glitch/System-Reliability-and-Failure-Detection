
import unittest

from src.features.block_feature_extractor import (
    FEATURES,
    iter_block_features,
)


class TestBlockFeatureExtractor(unittest.TestCase):

    def test_single_event(self):
        events = [
            {
                "block_id": "blk_100",
                "event_type": "receiving_block",
            }
        ]

        results = list(iter_block_features(events))

        self.assertEqual(len(results), 1)

        block_id, features = results[0]

        self.assertEqual(block_id, "blk_100")
        self.assertEqual(
            features["event_receiving_block"],
            1,
        )
        self.assertEqual(len(features), 26)

    def test_multiple_events_for_same_block(self):
        events = [
            {
                "block_id": "blk_100",
                "event_type": "receiving_block",
            },
            {
                "block_id": "blk_100",
                "event_type": "receiving_block",
            },
            {
                "block_id": "blk_100",
                "event_type": "allocateBlock",
            },
        ]

        results = list(iter_block_features(events))

        self.assertEqual(len(results), 1)

        _, features = results[0]

        self.assertEqual(
            features["event_receiving_block"],
            2,
        )
        self.assertEqual(
            features["event_allocateBlock"],
            1,
        )

    def test_multiple_blocks(self):
        events = [
            {
                "block_id": "blk_200",
                "event_type": "receiving_block",
            },
            {
                "block_id": "blk_100",
                "event_type": "allocateBlock",
            },
        ]

        results = list(iter_block_features(events))

        self.assertEqual(len(results), 2)

        block_ids = [block_id for block_id, _ in results]

        self.assertEqual(
            block_ids,
            ["blk_100", "blk_200"],
        )

    def test_unclassified_events_are_ignored(self):
        events = [
            {
                "block_id": "blk_100",
                "event_type": "receiving_block",
            },
            {
                "block_id": "blk_100",
                "event_type": "unclassified",
            },
            {
                "block_id": "blk_100",
                "event_type": "fsnamesystem_other",
            },
        ]

        results = list(iter_block_features(events))

        _, features = results[0]

        self.assertEqual(
            features["event_receiving_block"],
            1,
        )
        self.assertEqual(sum(features.values()), 1)

    def test_feature_order_and_zero_initialization(self):
        events = [
            {
                "block_id": "blk_100",
                "event_type": "allocateBlock",
            }
        ]

        results = list(iter_block_features(events))

        _, features = results[0]

        self.assertEqual(
            list(features.keys()),
            list(FEATURES),
        )

        for feature in FEATURES:
            self.assertIsInstance(features[feature], int)
            self.assertGreaterEqual(features[feature], 0)

        self.assertEqual(
            features["event_receiving_block"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
