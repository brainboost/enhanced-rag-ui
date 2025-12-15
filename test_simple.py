"""
Simple test for enhanced RAG application.
"""


def test_imports():
    """Test if all modules can be imported."""
    print("Testing imports...")

    try:
        from utils.config_manager import ConfigManager

        print("ConfigManager imported successfully")
    except Exception as e:
        print(f"ConfigManager import failed: {e}")
        return False

    try:
        from utils.metrics_tracker import MetricsTracker

        print("MetricsTracker imported successfully")
    except Exception as e:
        print(f"MetricsTracker import failed: {e}")
        return False

    try:
        from evaluation.trulens_integration import RAGEvaluator

        print("RAGEvaluator imported successfully")
    except Exception as e:
        print(f"RAGEvaluator import failed: {e}")
        return False

    try:
        from evaluation.feedback_functions import RAGFeedbackFunctions

        print("RAGFeedbackFunctions imported successfully")
    except Exception as e:
        print(f"RAGFeedbackFunctions import failed: {e}")
        return False

    try:
        from ui.components import UIComponents

        print("UIComponents imported successfully")
    except Exception as e:
        print(f"UIComponents import failed: {e}")
        return False

    try:
        from ui.chat_interface import ChatInterface

        print("EnhancedChatInterface imported successfully")
    except Exception as e:
        print(f"EnhancedChatInterface import failed: {e}")
        return False

    return True


def test_configuration():
    """Test configuration management."""
    print("\nTesting configuration...")

    try:
        from utils.config_manager import ConfigManager

        config = ConfigManager()

        # Test configuration updates
        ingestion_config = config.update_chunk_size(1024)
        print(f"Chunk size updated: {ingestion_config}")

        retrieval_config = config.update_top_k(10)
        print(f"Top-K updated: {retrieval_config}")

        style_config = config.update_answer_style("concise")
        print(f"Answer style updated: {style_config}")

        return True
    except Exception as e:
        print(f"Configuration test failed: {e}")
        return False


def test_evaluation():
    """Test evaluation functions."""
    print("\nTesting evaluation functions...")

    try:
        from evaluation.feedback_functions import RAGFeedbackFunctions

        # Test context relevance
        query = "What is machine learning?"
        context = ["Machine learning is a subset of artificial intelligence"]
        relevance = RAGFeedbackFunctions.context_relevance(query, context)
        print(f"Context relevance: {relevance:.3f}")

        # Test groundedness
        response = "Machine learning involves training algorithms on data"
        groundedness = RAGFeedbackFunctions.groundedness(context, response)
        print(f"Groundedness: {groundedness:.3f}")

        # Test answer relevance
        answer_relevance = RAGFeedbackFunctions.answer_relevance(query, response)
        print(f"Answer relevance: {answer_relevance:.3f}")

        # Test RAG triad
        triad = RAGFeedbackFunctions.rag_triad_score(
            relevance, groundedness, answer_relevance
        )
        print(f"RAG triad score: {triad:.3f}")

        return True
    except Exception as e:
        print(f"Evaluation test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Starting Enhanced RAG Application Tests")
    print("=" * 50)

    tests = [
        ("Import Tests", test_imports),
        ("Configuration Tests", test_configuration),
        ("Evaluation Tests", test_evaluation),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\nRunning {test_name}...")
        try:
            if test_func():
                passed += 1
                print(f"PASSED: {test_name}")
            else:
                print(f"FAILED: {test_name}")
        except Exception as e:
            print(f"ERROR: {test_name} - {e}")

    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("All tests passed! The application is ready to run.")
        return 0
    else:
        print(f"{total - passed} tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    exit(main())
