
import pytest
import importlib
from unittest import mock

# Test that the package can be imported
def test_import():
    pkg = importlib.import_module("atodo")
    assert pkg is not None

# Test that __version__ attribute exists
def test_version():
    pkg = importlib.import_module("atodo")
    assert hasattr(pkg, "__version__")

# Example test using mock to patch a function
@mock.patch("atodo.some_module.some_function", return_value=42)
def test_mocked_function(mock_func):
    from atodo.some_module import some_function
    result = some_function()
    assert result == 42
    mock_func.assert_called_once()

# Parametrized test example
@pytest.mark.parametrize("input,expected", [
    (1, 1),
    (2, 4),
    (3, 9),
])
def test_square(input, expected):
    assert input * input == expected
