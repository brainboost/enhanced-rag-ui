"""
Test script for enhanced RAG application.

This script tests the core components and functionality
of the enhanced RAG application.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def test_configuration():
    """Test configuration management."""
    print("\n🔧 Testing configuration...")

    try:
        from utils.config_manager import ConfigManager

        config = ConfigManager()

        # Test configuration updates
        ingestion_config = config.update_chunk_size(1024)
        print(f"✅ Chunk size updated: {ingestion_config}")

        retrieval_config = config.update_top_k(10)
        print(f"✅ Top-K updated: {retrieval_config}")

        style_config = config.update_answer_style("concise")
        print(f"✅ Answer style updated: {style_config}")

    except Exception as e:
        print(f"❌ Configuration test failed: {e}")


def test_evaluation():
    """Test evaluation functions."""
    print("\n📊 Testing evaluation functions...")

    try:
        from evaluation.feedback_functions import RAGFeedbackFunctions

        # Test context relevance
        query = "What is machine learning?"
        context = ["Machine learning is a subset of artificial intelligence"]
        relevance = RAGFeedbackFunctions.context_relevance(query, context)
        print(f"✅ Context relevance: {relevance:.3f}")

        # Test groundedness
        response = "Machine learning involves training algorithms on data"
        groundedness = RAGFeedbackFunctions.groundedness(context, response)
        print(f"✅ Groundedness: {groundedness:.3f}")

        # Test answer relevance
        answer_relevance = RAGFeedbackFunctions.answer_relevance(query, response)
        print(f"✅ Answer relevance: {answer_relevance:.3f}")

        # Test RAG triad
        triad = RAGFeedbackFunctions.rag_triad_score(
            relevance, groundedness, answer_relevance
        )
        print(f"✅ RAG triad score: {triad:.3f}")

    except Exception as e:
        print(f"❌ Evaluation test failed: {e}")


def test_metrics():
    """Test metrics tracking."""
    print("\n📈 Testing metrics tracking...")

    try:
        from utils.metrics_tracker import MetricsTracker

        tracker = MetricsTracker("test_metrics.json")

        # Test tracking an interaction
        metric = tracker.track_interaction(
            query="Test query",
            response="Test response",
            latency_ms=1500.0,
            input_tokens=10,
            output_tokens=25,
            context_relevance=0.8,
            groundedness=0.9,
            answer_relevance=0.85,
        )
        print(f"✅ Interaction tracked: {metric}")

        # Test aggregated metrics
        aggregated = tracker.get_aggregated_metrics()
        print(f"✅ Aggregated metrics: {aggregated}")

        # Test export
        export_data = tracker.export_metrics("json")
        print(f"✅ Export successful: {len(export_data)} characters")

        # Clean up test file
        os.remove("test_metrics.json")

    except Exception as e:
        print(f"❌ Metrics test failed: {e}")


def test_ui_components():
    """Test UI components."""
    print("\n🎛 Testing UI components...")

    try:
        # Test chart creation

        from ui.components import UIComponents

        test_data = [
            {
                "timestamp": "2024-01-01T10:00:00",
                "context_relevance": 0.8,
                "groundedness": 0.9,
                "answer_relevance": 0.85,
                "rag_triad_score": 0.85,
            }
        ]

        chart = UIComponents.create_evaluation_chart(test_data)
        print(f"✅ Evaluation chart created: {type(chart).__name__}")

        latency_chart = UIComponents.create_latency_chart(test_data)
        print(f"✅ Latency chart created: {type(latency_chart).__name__}")

        cost_chart = UIComponents.create_cost_chart(test_data)
        print(f"✅ Cost chart created: {type(cost_chart).__name__}")

        # Test CSS
        css = UIComponents.create_custom_css()
        print(f"✅ Custom CSS created: {len(css)} characters")

    except Exception as e:
        print(f"❌ UI components test failed: {e}")


def test_integration():
    """Test integration between components."""
    print("\n🔗 Testing integration...")

    try:
        from ui.chat_interface import ChatInterface

        # Test interface creation
        interface = ChatInterface()
        print("✅ User interface created")

        # Test metrics data retrieval
        metrics_data = interface.get_metrics_data()
        print(f"✅ Metrics data retrieved: {list(metrics_data.keys())}")

        # Test system status
        status = interface.get_system_status()
        print(f"✅ System status: {list(status.keys())}")

        return True
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Starting Enhanced RAG Application Tests")
    print("=" * 50)

    tests = [
        ("Configuration Tests", test_configuration),
        ("Evaluation Tests", test_evaluation),
        ("Metrics Tests", test_metrics),
        ("UI Components Tests", test_ui_components),
        ("Integration Tests", test_integration),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n🧪 Running {test_name}...")
        try:
            if test_func():
                passed += 1
                print(f"PASSED: {test_name}")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")

    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! The application is ready to run.")
        return 0
    else:
        print(f"⚠️  {total - passed} tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
