"""Unit tests for R5 Multilingual (en, te, hi), Voice Summary & Onboarding."""

import unittest

from i18n_r5 import (
    SPEECH_LOCALES,
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
    build_spoken_summary,
    get_onboarding_steps,
    t,
    translate_nav_label,
)


class TestR5AccessibilityAndI18n(unittest.TestCase):
    def test_1_all_translation_keys_present_for_en_te_hi(self):
        for key, lang_map in TRANSLATIONS.items():
            for lang in SUPPORTED_LANGUAGES:
                self.assertIn(lang, lang_map, f"Missing '{lang}' for key '{key}'")
                self.assertTrue(lang_map[lang].strip(), f"Empty '{lang}' for key '{key}'")
        self.assertEqual(t("app_title", "te"), TRANSLATIONS["app_title"]["te"])
        self.assertEqual(t("app_title", "hi"), TRANSLATIONS["app_title"]["hi"])
        self.assertNotEqual(translate_nav_label("Fair Allocation Dashboard (R3)", "te"), "Fair Allocation Dashboard (R3)")
        self.assertNotEqual(translate_nav_label("Fair Allocation Dashboard (R3)", "hi"), "Fair Allocation Dashboard (R3)")

    def test_2_spoken_summary_generated_in_all_languages(self):
        self.assertEqual(SPEECH_LOCALES["te"], "te-IN")
        self.assertEqual(SPEECH_LOCALES["hi"], "hi-IN")
        for lang in SUPPORTED_LANGUAGES:
            summary = build_spoken_summary(lang, avg_lpcd=48.5, low_equity_count=2, open_complaints=3, flagged_areas=["Hill Top", "Old Town"])
            self.assertIn("48.5", summary)
            self.assertIn("Hill Top", summary)

    def test_3_onboarding_has_at_most_5_steps_in_each_language(self):
        for lang in SUPPORTED_LANGUAGES:
            steps = get_onboarding_steps(lang)
            self.assertGreaterEqual(len(steps), 3)
            self.assertLessEqual(len(steps), 5)
            for step in steps:
                self.assertTrue(step["title"].strip())
                self.assertTrue(step["body"].strip())


if __name__ == "__main__":
    unittest.main()
