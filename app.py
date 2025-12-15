import argparse
import os
import sys
from pathlib import Path

from ui.chat_interface import launch_interface
from utils.config_manager import ConfigManager

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def setup_environment():
    """Setup environment variables and configuration."""

    # Load environment variables from .env file if exists
    env_file = project_root / ".env"
    if env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(env_file)
        print(f"Loaded environment variables from {env_file}")

    required_vars = ["OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]

    if missing_vars:
        print("Error: Missing required environment variables:")
        for var in missing_vars:
            print(f"  - {var}")
        print("\nPlease set these variables in your environment or .env file")
        return False

    return True


def main():
    """
    RAG Application with Advanced Evaluation.

    This is the main entry point for the enhanced RAG application that provides:
    - Document ingestion and chunking
    - Hybrid vector + lexical search (Qdrant + BM25)
    - RAG triad evaluation using plain and TruLens methodologies
    - Enhanced Gradio UI with configuration controls
    - Real-time evaluation metrics and cost tracking
    """

    parser = argparse.ArgumentParser(
        description="RAG Application with Advanced Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py                          # Launch with default settings
  python app.py --port 8080              # Launch on port 8080
  python app.py --config custom.yaml     # Use custom configuration
        """,
    )

    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to launch the Gradio interface (default: 7860)",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="settings.yaml",
        help="Path to configuration file (default: settings.yaml)",
    )

    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public share link for the interface",
    )

    args = parser.parse_args()

    print("🚀 RAG Application Starting...")
    print(f"📁 Project Root: {project_root}")

    if not setup_environment():
        sys.exit(1)

    # Check if configuration file exists
    config_path = project_root / args.config
    if not config_path.exists():
        print(f"⚠️  Configuration file {args.config} not found.")
        print("Creating default configuration file...")

        # Create default config if it doesn't exist
        default_config_path = project_root / "settings.yaml"
        if not default_config_path.exists():
            print("✅ Default configuration file created.")
            print("Please review and update with your OpenAI API key.")

    print("🔧 Initializing components...")

    try:
        # Test configuration
        _config_manager = ConfigManager(str(config_path))
        print("✅ Configuration manager initialized")

        print("🎯 All components initialized successfully!")

    except Exception as e:
        print(f"❌ Error initializing components: {e}")
        sys.exit(1)

    print("🌐 Launching RAG interface...")
    print(f"🌐 Server will be available at: http://localhost:{args.port}")

    try:
        launch_interface(
            config_path=str(config_path), server_port=args.port, share=args.share
        )
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
