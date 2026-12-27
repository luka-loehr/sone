from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import judge_budget as budget


class JudgeBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        home = patch.object(Path, 'home', return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def test_parallel(self):
        def book(_):
            try:
                budget.reserve(b'fixture')
                return True
            except RuntimeError:
                return False
        with ThreadPoolExecutor(5) as pool:
            self.assertEqual(sum(pool.map(book, range(130))), 120)

    def test_month(self):
        with patch.object(budget, 'MONTHLY', 1):
            budget.reserve(b'fixture')
            with self.assertRaises(RuntimeError):
                budget.reserve(b'fixture')

    def test_limits(self):
        for count in (1, 2, 3, 10):
            budget.validate_runs(count)
        for count in (0, 11):
            with self.assertRaises(ValueError):
                budget.validate_runs(count)
        with self.assertRaises(ValueError):
            budget.reserve(bytes(12 * 1024 * 1024 + 1))

    def test_no_retry_after_ambiguous_or_permanent_failure(self):
        with patch.dict('os.environ', GEMINI_API_KEY='fixture'):
            import listen
        f = self.root / 'clip'
        f.write_bytes(b'fixture')
        for error, expected in [(TimeoutError(), 1), (HTTPError('',400,'',{},None),1),
                                (HTTPError('',503,'',{},None),3)]:
            if isinstance(error, HTTPError):
                self.addCleanup(error.close)
            with patch('urllib.request.urlopen', side_effect=error) as send, patch('time.sleep'):
                with self.assertRaises(type(error)):
                    listen.ask(f, 1, 2, 3)
                self.assertEqual(send.call_count, expected)
