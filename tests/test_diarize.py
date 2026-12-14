from unittest.mock import Mock

import pytest

from transcriber.diarize import DiarizationError, load_pipeline


def test_missing_pipeline_reports_access_error() -> None:
    factory = Mock()
    factory.from_pretrained.return_value = None
    with pytest.raises(DiarizationError, match="model access"):
        load_pipeline(factory, "test-model", None)


def test_loader_type_error_is_not_retried_with_legacy_credentials() -> None:
    factory = Mock()
    factory.from_pretrained.side_effect = TypeError("invalid model")
    with pytest.raises(DiarizationError, match="invalid model"):
        load_pipeline(factory, "test-model", "test-token")
    factory.from_pretrained.assert_called_once_with("test-model", token="test-token")
