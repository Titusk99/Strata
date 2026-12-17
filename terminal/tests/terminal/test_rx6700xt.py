import unittest
from pathlib import Path
from unittest.mock import patch

import qwen4_rx6700xt as runner


class RadeonProfile(unittest.TestCase):
    def test_gsq_keeps_target_and_routing(self):
        baseline = runner.gsq_arguments(Path("models"), 4, False)
        fast = runner.gsq_arguments(Path("models"), 4, True)
        self.assertEqual(fast[:len(baseline)], baseline)
        self.assertEqual(fast[len(baseline):], [
            "--mtp-draft-vocab", str(runner.DATA / "draft_vocab_fr.bin"), "--mtp-q4", "all"])
        self.assertIn("--deterministic", fast)
        self.assertEqual(fast[fast.index("--pcie-frac") + 1], "1")
        self.assertIn("IQ2_S", fast[fast.index("--native") + 1])
        self.assertTrue(Path(fast[fast.index("--expert-profile") + 1]).is_file())
        self.assertTrue(Path(fast[fast.index("--mtp-draft-vocab") + 1]).is_file())
        self.assertNotIn("STRATA_VERIFY_DEVICE_HITS", runner.GSQ_ENV)

    def test_only_drafting_changes(self):
        def options(spec):
            args = runner.arguments(Path("models"), spec)
            self.assertEqual(len(args) % 2, 0)
            return dict(zip(args[::2], args[1::2]))

        base, draft = options(0), options(3)
        self.assertEqual(base["--ple-io"], "direct")
        self.assertEqual(base["--expert-cache"], "auto")
        self.assertEqual(base["--kv"], "int8")
        self.assertNotIn("--kv-grow", base)
        self.assertEqual(base["--vram-reserve-mib"], "1152")
        self.assertEqual(base["--ram-keep-gib"], "7")
        self.assertEqual(base.pop("--spec"), "2")
        self.assertEqual(draft.pop("--spec"), "3")
        self.assertIn("mtp", draft.pop("--mtp"))
        self.assertEqual(base, draft)

    @patch("qwen4_rx6700xt.Eng")
    def test_cached_prompt_invalidates_timing(self, engine):
        tok = unittest.mock.Mock()
        tok.encode.return_value.ids = [1, 2]
        engine.return_value.solo.return_value = ([3], "DONE 1 2 10 20 length 0 0 1", .03, .03)
        with self.assertRaises(RuntimeError):
            list(runner.run(Path("models"), tok, 0, ["test"], 1, "test"))
        engine.return_value.close.assert_called_once()
