"""
Pytest configuration and shared fixtures for biomedmcp tests
"""
import pytest
import json
from unittest.mock import Mock, MagicMock, patch
from typing import Dict, Any, List


@pytest.fixture
def mock_pubmed_search_response() -> Dict[str, Any]:
    """Mock response from PubMed search API"""
    return {
        "esearchresult": {
            "count": "2",
            "retmax": "2",
            "idlist": ["12345678", "87654321"]
        }
    }


@pytest.fixture
def mock_pubmed_summary_response() -> Dict[str, Any]:
    """Mock response from PubMed summary API"""
    return {
        "result": {
            "12345678": {
                "title": "Test Article on AI in Medicine",
                "authors": [{"name": "Smith J"}, {"name": "Doe J"}],
                "fulljournalname": "Journal of Medical AI",
                "pubdate": "2024 Jan",
                "elocationid": "doi: 10.1234/test.123"
            },
            "87654321": {
                "title": "Machine Learning for Diagnosis",
                "authors": [{"name": "Johnson A"}],
                "source": "AI Health Journal",
                "pubdate": "2023 Dec"
            }
        }
    }


@pytest.fixture
def mock_pubmed_abstract_xml() -> bytes:
    """Mock XML response for PubMed abstract"""
    return b"""<?xml version="1.0" encoding="UTF-8"?>
    <PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <Article>
                    <Abstract>
                        <AbstractText>This is a test abstract about AI in medicine.</AbstractText>
                    </Abstract>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>
    """


@pytest.fixture
def mock_web_search_html() -> str:
    """Mock HTML response from DuckDuckGo search"""
    return """
    <html>
        <body>
            <div class="result">
                <a class="result__a" href="/url?uddg=https%3A%2F%2Fexample.com%2Farticle1">
                    Test Result 1
                </a>
            </div>
            <div class="result">
                <a class="result__a" href="/url?uddg=https%3A%2F%2Fexample.com%2Farticle2">
                    Test Result 2
                </a>
            </div>
        </body>
    </html>
    """


@pytest.fixture
def mock_web_content_html() -> str:
    """Mock HTML content from a webpage"""
    return """
    <html>
        <head><title>Test Page</title></head>
        <body>
            <main>
                <h1>Main Heading</h1>
                <p>This is a test paragraph with important information about medical AI.</p>
                <p>Another paragraph with more details.</p>
            </main>
        </body>
    </html>
    """


@pytest.fixture
def mock_mcp_tools_response() -> Dict[str, Any]:
    """Mock response from MCP tools/list endpoint"""
    return {
        "jsonrpc": "2.0",
        "result": {
            "tools": [
                {
                    "name": "pubmed_search",
                    "description": "Search PubMed for articles",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "max_results": {"type": "integer"}
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "web_search",
                    "description": "Search the web",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"}
                        },
                        "required": ["query"]
                    }
                }
            ]
        },
        "id": "test-id"
    }


@pytest.fixture
def mock_mcp_initialize_response() -> Dict[str, Any]:
    """Mock response from MCP initialize endpoint"""
    return {
        "jsonrpc": "2.0",
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "BioMed-MCP-Server", "version": "0.1.0"},
            "instructions": "Test server"
        },
        "id": "test-id"
    }


@pytest.fixture
def mock_tool_call_response() -> Dict[str, Any]:
    """Mock response from MCP tools/call endpoint"""
    return {
        "jsonrpc": "2.0",
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({
                        "status": "success",
                        "count": 1,
                        "results": [{"title": "Test", "pmid": "12345"}]
                    })
                }
            ]
        },
        "id": "test-id"
    }
