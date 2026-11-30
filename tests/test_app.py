"""Streamlit AppTest integration tests across all SOCAssess pages."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestSOCAssessApp(unittest.TestCase):
    def test_dashboard_loads_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.metric), 4)

    def test_dataset_page_loads_and_preprocesses(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.switch_page("app_pages/dataset.py").run()
        self.assertFalse(at.exception)

        # Submit the preprocessing form
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)

    def test_clustering_page_switches_all_three_algorithms(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.switch_page("app_pages/clustering.py").run()
        self.assertFalse(at.exception)

        # Switch to DBSCAN
        at.get("segmented_control")[0].set_value("DBSCAN").run()
        self.assertFalse(at.exception)

        # Switch to Hierarchical
        at.get("segmented_control")[0].set_value("Hierarchical").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 1)

    def test_profiles_and_about_pages_load_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.switch_page("app_pages/profiles.py").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.dataframe), 2)

        at.switch_page("app_pages/about.py").run()
        self.assertFalse(at.exception)

    def test_csv_upload_and_synthetic_generation(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.switch_page("app_pages/dataset.py").run()
        self.assertFalse(at.exception)

        # Generate custom synthetic alert count
        at.slider(key="syn_rows_slider").set_value(120).run()
        at.button(key="btn_generate_synthetic").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["raw_df"]), 120)

        # Upload a synthetic CSV file
        csv_bytes = (
            "alert_id,severity,protocol,bytes_transferred,packet_count,failed_attempts,risk_score\n"
            + "\n".join(
                f"A-{i},{'High' if i % 2 == 0 else 'Low'},TCP,{1000 + i * 50},{20 + i},{i % 10},{30 + i * 2}"
                for i in range(15)
            )
        ).encode("utf-8")
        at.file_uploader(key="csv_file_uploader").upload(
            "custom_alerts.csv", csv_bytes, mime_type="text/csv"
        ).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["raw_df"]), 15)


if __name__ == "__main__":
    unittest.main()
