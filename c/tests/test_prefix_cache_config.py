import os
import tempfile
import unittest
from pathlib import Path

from prefix_cache_config import cache_entries, disk_namespace


@unittest.skipUnless(os.name == "posix", "private POSIX cache directories")
class PrefixCacheConfigTest(unittest.TestCase):
    def test_weights_and_settings_invalidate_namespace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            weights = model / "model.safetensors"
            weights.write_bytes(b"old")
            engine = root / "engine"
            engine.write_bytes(b"engine")
            one = disk_namespace(root / "cache", model, engine, {}, 8192)
            self.assertEqual(one, disk_namespace(root / "cache", model, engine, {}, 8192))
            self.assertNotEqual(one, disk_namespace(root / "cache", model, engine, {}, 16384))
            weights.write_bytes(b"new contents")
            self.assertNotEqual(one, disk_namespace(root / "cache", model, engine, {}, 8192))
            self.assertEqual(Path(one).stat().st_mode & 0o777, 0o700)

    def test_listing_and_clearing_only_touch_cache_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / ("a" * 64)
            folder.mkdir(mode=0o700)
            checkpoint = folder / "256-0123456789abcdef.kv"
            checkpoint.write_bytes(b"cache")
            checkpoint.chmod(0o600)
            unrelated = folder / "unrelated"
            unrelated.write_bytes(b"keep")
            self.assertEqual([row["id"] for row in cache_entries(root)], [checkpoint.name])
            self.assertEqual(len(cache_entries(root, folder.name, checkpoint.name, clear=True)), 1)
            self.assertFalse(checkpoint.exists())
            self.assertTrue(unrelated.exists())
