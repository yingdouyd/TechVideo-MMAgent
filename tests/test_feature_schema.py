from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.features.feature_schema import TextFeatures


def test_text_features_validates_score_bounds():
    with pytest.raises(ValidationError):
        TextFeatures(video_id="v001", clarity_score=1.5)


def test_text_features_defaults():
    features = TextFeatures(video_id="v001")
    assert features.topic_specificity == 0.5
    assert features.main_topic == "unknown"
