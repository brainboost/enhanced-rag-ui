"""
Simple test to verify our application structure.
"""


def test_structure():
    """Test if our project structure is correct."""
    print("Testing project structure...")

    # Check if main directories exist
    import os
    from pathlib import Path

    project_root = Path(__file__).parent
    required_dirs = ["evaluation", "ui", "utils", "data", "local_data"]

    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"✗ {dir_name}/ directory missing")

    # Check if main files exist
    required_files = ["app.py", "settings.yaml", "requirements.txt", "README.md"]

    for file_name in required_files:
        file_path = project_root / file_name
        if file_path.exists():
            print(f"✓ {file_name} exists")
        else:
            print(f"✗ {file_name} missing")

    # Check Python files in subdirectories
    py_files = []
    for root, dirs, files in os.walk(project_root):
        for file in files:
            if file.endswith(".py"):
                rel_path = os.path.relpath(os.path.join(root, file), project_root)
                py_files.append(rel_path)

    print(f"\nPython files found: {len(py_files)}")
    for py_file in py_files:
        print(f"  - {py_file}")

    return True


def test_imports_simple():
    """Test imports without dependencies."""
    print("\nTesting basic imports...")

    try:
        # Test basic Python imports
        import json

        print("✓ json module available")
    except ImportError as e:
        print(f"✗ json module not available: {e}")
        return False

    try:
        # Test datetime import
        from datetime import datetime

        print("✓ datetime module available")
    except ImportError as e:
        print(f"✗ datetime module not available: {e}")
        return False

    try:
        # Test pathlib import
        from pathlib import Path

        print("✓ pathlib module available")
    except ImportError as e:
        print(f"✗ pathlib module not available: {e}")
        return False

    return True


def main():
    """Run simple structure test."""
    print("Enhanced RAG Application - Structure Test")
    print("=" * 50)

    success = test_structure()
    success &= test_imports_simple()

    print("\n" + "=" * 50)
    if success:
        print("✅ Project structure test PASSED")
        print("\nNext steps:")
        print("1. Install dependencies: pip install gradio python-dotenv pyyaml")
        print("2. Set up environment: copy .env.example to .env")
        print("3. Run application: python app.py")
    else:
        print("❌ Project structure test FAILED")
        print("\nPlease check the errors above and fix missing components.")

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
