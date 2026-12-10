"""End-to-end Streamlit UI regression tests across all five CineMatch AI pages."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest


APP_MAIN_PATH = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


class TestStreamlitApp(unittest.TestCase):
    """Verify all five pages and interactive user flows in app/main.py."""

    def test_all_pages_and_interactive_flows(self) -> None:
        at = AppTest.from_file(APP_MAIN_PATH, default_timeout=30).run()
        self.assertFalse(at.exception, f"Home Dashboard raised exception: {at.exception}")

        # Explore Movies: search, genre filter, and Similar button
        at.sidebar.radio(key="nav_page").set_value("Explore Movies").run()
        self.assertFalse(at.exception)
        at.text_input[0].set_value("Star Wars").run()
        at.selectbox[0].set_value("Sci-Fi").run()
        self.assertFalse(at.exception)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["selected_seed_movie_id"])

        # Rate Movies: save a rating into session state
        at.sidebar.radio(key="nav_page").set_value("Rate Movies").run()
        self.assertFalse(at.exception)
        rate_buttons = [btn for btn in at.button if btn.label == "Rate"]
        self.assertGreater(len(rate_buttons), 0)
        rate_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertGreater(len(at.session_state["user_ratings"]), 0)

        # Movie Recommendations: switch strategies and existing dataset user mode
        at.sidebar.radio(key="nav_page").set_value("Movie Recommendations").run()
        self.assertFalse(at.exception)
        for strategy in ("hybrid", "content", "collaborative"):
            at.selectbox[0].set_value(strategy).run()
            self.assertFalse(at.exception)
        at.radio[0].set_value("Existing Dataset User").run()
        self.assertFalse(at.exception)

        # Analytics: verify charts & benchmark tab render cleanly
        at.sidebar.radio(key="nav_page").set_value("Analytics").run()
        self.assertFalse(at.exception)

    def test_missing_dataset_shows_friendly_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_data_dir = Path(tmpdir) / "data" / "ml-100k"
            st.cache_resource.clear()
            try:
                with patch("src.data_loader.DEFAULT_DATA_DIR", missing_data_dir):
                    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=30).run()
                self.assertFalse(at.exception)
                error_texts = [err.value for err in at.error]
                self.assertTrue(any("Dataset Not Found" in msg for msg in error_texts))
                self.assertTrue(missing_data_dir.parent.is_dir())
            finally:
                st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
