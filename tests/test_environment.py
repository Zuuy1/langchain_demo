from importlib.metadata import version


def test_langchain_agent_stack_imports() -> None:
    import langchain
    import langchain_core
    import langchain_deepseek
    import langchain_openai
    import langgraph

    assert langchain.__version__
    assert langchain_core.__version__
    assert langchain_deepseek.__version__
    assert langchain_openai.__version__
    assert langgraph


def test_openai_application_imports() -> None:
    import openai
    import pydantic

    assert version("openai") == openai.__version__
    assert version("pydantic") == pydantic.__version__


def test_fastapi_stack_imports() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.get("/health")(lambda: {"ok": True})

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"ok": True}

