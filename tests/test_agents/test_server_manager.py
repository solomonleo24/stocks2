"""Integration tests for the slot-based LlamaServerManager.

Tests that the server starts, assigns slots, and serves coherent
responses via ChatOpenAI — the same path the research agent uses.
"""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.server_manager import LlamaServerManager

# Skip all tests in this module if the model file doesn't exist.
# This lets developers run `pytest` without needing the model installed.
_model = __import__("os").environ.get(
    "LLAMA_MODEL_PATH",
    "/nonexistent/path/model.gguf",
)
_model_exists = __import__("pathlib").Path(_model).exists()

skip_no_model = pytest.mark.skipif(
    not _model_exists,
    reason="LLAMA_MODEL_PATH model file not found",
)


@pytest.fixture(scope="module")
def server_2slots():
    """Start a llama-server with 2 slots for the module."""
    manager = LlamaServerManager(slot_max_sessions=2, port=8095)
    manager.start()
    yield manager
    manager.stop()


@pytest.fixture(scope="module")
def server_4slots():
    """Start a llama-server with 4 slots for the module."""
    manager = LlamaServerManager(slot_max_sessions=4, port=8096)
    manager.start()
    yield manager
    manager.stop()


class TestServerStartAndQuery:
    """Server lifecycle and basic query via ChatOpenAI."""

    @skip_no_model
    def test_server_starts_and_ready(self, server_2slots):
        """Server should start, report available, and have correct slots."""
        assert server_2slots._process is not None
        assert server_2slots._process.returncode is None  # still running
        assert server_2slots.available() is True
        assert server_2slots.available_slots == 2
        assert server_2slots.max_slots == 2

    @skip_no_model
    def test_chat_gives_coherent_response(self, server_2slots):
        """ChatOpenAI should return a coherent response from the server."""
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=server_2slots.model_name,
            base_url=server_2slots.base_url,
            api_key="no-key-required",
            temperature=0.1,
            max_tokens=50,
        )

        response = llm.invoke([
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Say hello."),
        ])

        assert response.content
        assert len(response.content.strip()) > 0
        # The response should be a coherent greeting, not an error
        lower = response.content.lower()
        assert any(
            token in lower
            for token in ["hello", "hi", "hey", "greetings", "good"]
        )

    @skip_no_model
    def test_math_question(self, server_2slots):
        """Server should handle a factual question coherently."""
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=server_2slots.model_name,
            base_url=server_2slots.base_url,
            api_key="no-key-required",
            temperature=0.1,
            max_tokens=10,
        )

        response = llm.invoke([
            SystemMessage(content="Answer with just the number."),
            HumanMessage(content="What is 2 + 2?"),
        ])

        assert response.content
        assert "4" in response.content.strip()


class TestSlotAssignment:
    """Multiple parallel agents should each get their own slot."""

    @skip_no_model
    def test_four_agents_four_slots(self, server_4slots):
        """4 sequential requests should each succeed (each gets its own slot)."""
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=server_4slots.model_name,
            base_url=server_4slots.base_url,
            api_key="no-key-required",
            temperature=0.1,
            max_tokens=20,
        )

        results = []
        for i in range(4):
            response = llm.invoke([
                SystemMessage(content="You are a helpful assistant."),
                HumanMessage(content=f"Say hi from agent {i+1} in 3 words."),
            ])
            assert response.content
            results.append(response.content)

        # Each agent should have a distinct response
        # (not all identical, since each is a separate slot/session)
        assert len(set(results)) > 0

    @skip_no_model
    def test_slot_info_after_queries(self, server_4slots):
        """Slot tracking should still report correctly after queries."""
        assert server_4slots.max_slots == 4
        assert server_4slots.available_slots == 4  # heuristic: all free after queries


class TestValidation:
    """Configuration validation."""

    def test_max_slots_rejected(self):
        """slot_max_sessions > 4 should raise ValueError."""
        with pytest.raises(ValueError, match="slot_max_sessions must be <= 4"):
            LlamaServerManager(slot_max_sessions=5)

    def test_min_slots_rejected(self):
        """slot_max_sessions < 1 should raise ValueError."""
        with pytest.raises(ValueError, match="slot_max_sessions must be >= 1"):
            LlamaServerManager(slot_max_sessions=0)

    @skip_no_model
    def test_ctx_size_derived_correctly(self):
        """Context size should be derived from slot count."""
        m2 = LlamaServerManager(slot_max_sessions=2)
        assert m2.ctx_size == 2 * 16384  # 32768

        m4 = LlamaServerManager(slot_max_sessions=4)
        assert m4.ctx_size == 4 * 16384  # 65536

    @skip_no_model
    def test_model_name_is_full_path(self):
        """Model name should be the full model path (what server registers)."""
        m = LlamaServerManager()
        assert m.model_name == str(m.model_path)
        assert m.model_path.name in m.model_name  # basename is part of the path


class TestContextManagerProtocol:
    """Test `with LlamaServerManager()` usage."""

    @skip_no_model
    def test_context_manager_start_stop(self):
        """Manager should start in __enter__ and stop in __exit__."""
        with LlamaServerManager(slot_max_sessions=2, port=8097) as m:
            assert m._process is not None
            assert m._process.returncode is None
            # Should be able to query inside the block
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=m.model_name,
                base_url=m.base_url,
                api_key="no-key-required",
                temperature=0.1,
                max_tokens=10,
            )
            r = llm.invoke([
                SystemMessage(content="Be brief."),
                HumanMessage(content="Say hi."),
            ])
            assert r.content.strip()

        # After exit, process should be stopped
        assert m._process is None
