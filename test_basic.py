"""
Simple test without Unicode characters.
"""


def test_basic():
    """Test basic functionality."""
    print("Testing basic functionality...")

    # Test imports
    try:
        import json

        print("json: OK")
    except ImportError as e:
        print(f"json: FAILED - {e}")
        return False

    try:
        from datetime import datetime

        print("datetime: OK")
    except ImportError as e:
        print(f"datetime: FAILED - {e}")
        return False

    try:
        from pathlib import Path

        print("pathlib: OK")
    except ImportError as e:
        print(f"pathlib: FAILED - {e}")
        return False

    return True


def main():
    """Run test."""
    print("Enhanced RAG Application - Simple Test")
    print("=" * 30)

    if test_basic():
        print("All basic tests PASSED")
        return 0
    else:
        print("Some tests FAILED")
        return 1


if __name__ == "__main__":
    exit(main())
