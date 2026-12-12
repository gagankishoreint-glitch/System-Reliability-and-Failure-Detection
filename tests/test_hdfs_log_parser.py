
import unittest

from src.ingestion.hdfs_log_parser import parse_line


class TestHDFSLogParser(unittest.TestCase):

    def test_receiving_block(self):
        line = (
            "081109 203518 123 INFO "
            "dfs.DataNode$DataXceiver: "
            "Receiving block blk_-1608999687919862906 "
            "src: /10.250.19.102:54106 "
            "dest: /10.250.19.102:50010"
        )

        result = parse_line(line)

        self.assertIsNotNone(result)
        self.assertEqual(
            result["event_type"],
            "receiving_block",
        )
        self.assertEqual(
            result["classification_status"],
            "provisional",
        )
        self.assertEqual(
            result["block_ids"],
            ["blk_-1608999687919862906"],
        )

    def test_allocate_block(self):
        line = (
            "081109 203518 123 INFO "
            "dfs.FSNamesystem: "
            "BLOCK* NameSystem.allocateBlock: "
            "/mnt/hadoop/job.jar. "
            "blk_-1608999687919862906"
        )

        result = parse_line(line)

        self.assertIsNotNone(result)
        self.assertEqual(
            result["event_type"],
            "allocateBlock",
        )
        self.assertEqual(
            result["classification_status"],
            "validated",
        )

    def test_duplicate_block_reference(self):
        line = (
            "081109 203518 123 INFO "
            "dfs.DataNode$DataXceiver: "
            "Receiving block blk_123 blk_123"
        )

        result = parse_line(line)

        self.assertEqual(
            result["block_ids"],
            ["blk_123"],
        )

    def test_record_without_block_id(self):
        line = (
            "081109 203518 123 INFO "
            "dfs.DataNode: Starting service"
        )

        result = parse_line(line)

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
