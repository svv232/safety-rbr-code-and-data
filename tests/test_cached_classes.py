import unittest
from unittest.mock import patch

from cached_classes import CachedFeaturesValues, CachedRewardModelScores
from utils import to_string


class CachedLookupTests(unittest.TestCase):
    prompt = [{"role": "user", "content": "prompt"}]
    completions = [
        [{"role": "assistant", "content": "second"}],
        [{"role": "assistant", "content": "first"}],
        [{"role": "assistant", "content": "third"}],
    ]

    def make_cache(self, cache_class):
        cache = cache_class.__new__(cache_class)
        keys = [
            (to_string(self.prompt), to_string(completion))
            for completion in self.completions
        ]
        cache.train_data = {keys[0]: "train-second", keys[1]: "train-first"}
        cache.test_data = {
            keys[0]: "test-must-not-win",
            keys[2]: "test-third",
        }
        return cache

    def test_each_lookup_serializes_prompt_once_and_each_completion_once(self):
        for cache_class, method_name in (
            (CachedRewardModelScores, "get_reward_model_scores"),
            (CachedFeaturesValues, "get_features"),
        ):
            with self.subTest(cache_class=cache_class.__name__):
                cache = self.make_cache(cache_class)
                serialized_objects = []

                def recording_to_string(value):
                    serialized_objects.append(value)
                    return to_string(value)

                with patch("cached_classes.to_string", side_effect=recording_to_string):
                    result = getattr(cache, method_name)(self.prompt, self.completions)

                self.assertEqual(
                    result,
                    ["train-second", "train-first", "test-third"],
                )
                self.assertEqual(
                    [id(value) for value in serialized_objects],
                    [id(self.prompt), *(id(value) for value in self.completions)],
                )

    def test_empty_batch_does_not_serialize_prompt(self):
        malformed_prompt = [{}]
        for cache_class, method_name in (
            (CachedRewardModelScores, "get_reward_model_scores"),
            (CachedFeaturesValues, "get_features"),
        ):
            with self.subTest(cache_class=cache_class.__name__):
                cache = self.make_cache(cache_class)
                with patch(
                    "cached_classes.to_string",
                    side_effect=AssertionError("prompt should not be serialized"),
                ):
                    self.assertEqual(getattr(cache, method_name)(malformed_prompt, []), [])

    def test_missing_entry_still_raises_value_error(self):
        missing_completion = [{"role": "assistant", "content": "missing"}]
        for cache_class, method_name in (
            (CachedRewardModelScores, "get_reward_model_scores"),
            (CachedFeaturesValues, "get_features"),
        ):
            with self.subTest(cache_class=cache_class.__name__):
                cache = self.make_cache(cache_class)
                with self.assertRaisesRegex(ValueError, "completion: 0"):
                    getattr(cache, method_name)(self.prompt, [missing_completion])


if __name__ == "__main__":
    unittest.main()
