import vision_inference_regression


def test_version_is_a_dotted_string() -> None:
    parts = vision_inference_regression.__version__.split(".")
    assert len(parts) >= 3
    assert all(part.isdigit() for part in parts[:3])
