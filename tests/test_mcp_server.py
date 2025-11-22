"""
Tests for biomed_mcpserver module
"""
import pytest
import json
from unittest.mock import Mock, patch, MagicMock

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from biomed_mcpserver import (
    MCPMessage, MCPRequest, MCPResponse, Tool,
    ServerCapabilities, ClientCapabilities, Implementation,
    MCPManifest, handle_initialize_request, handle_ping_request,
    execute_tool, MCP_TOOLS, MCP_PROTOCOL_VERSION
)


class TestMCPMessage:
    """Tests for MCP message classes"""

    def test_mcp_request_to_dict(self):
        """Test MCPRequest serialization"""
        request = MCPRequest(
            request_id="test-123",
            tool_name="pubmed_search",
            parameters={"query": "test"},
            input_value="optional input"
        )
        result = request.to_dict()

        assert result["request_id"] == "test-123"
        assert result["tool_name"] == "pubmed_search"
        assert result["parameters"] == {"query": "test"}
        assert result["input_value"] == "optional input"

    def test_mcp_request_from_dict(self):
        """Test MCPRequest deserialization"""
        data = {
            "request_id": "test-456",
            "tool_name": "web_search",
            "parameters": {"query": "AI"},
            "input_value": None
        }
        request = MCPRequest.from_dict(data)

        assert request.request_id == "test-456"
        assert request.tool_name == "web_search"
        assert request.parameters == {"query": "AI"}

    def test_mcp_response_to_dict(self):
        """Test MCPResponse serialization"""
        response = MCPResponse(
            request_id="test-789",
            status="success",
            response={"count": 5},
            error=None
        )
        result = response.to_dict()

        assert result["request_id"] == "test-789"
        assert result["status"] == "success"
        assert result["response"] == {"count": 5}
        assert "error" not in result or result["error"] is None

    def test_mcp_response_with_error(self):
        """Test MCPResponse with error"""
        response = MCPResponse(
            request_id="test-error",
            status="error",
            response=None,
            error="Something went wrong"
        )
        result = response.to_dict()

        assert result["status"] == "error"
        assert result["error"] == "Something went wrong"


class TestTool:
    """Tests for Tool class"""

    def test_tool_to_dict(self):
        """Test Tool serialization"""
        tool = Tool(
            name="test_tool",
            description="A test tool",
            input_schema={"type": "object", "properties": {"param": {"type": "string"}}}
        )
        result = tool.to_dict()

        assert result["name"] == "test_tool"
        assert result["description"] == "A test tool"
        assert "input_schema" in result

    def test_tool_default_schema(self):
        """Test Tool with default schema"""
        tool = Tool(name="simple_tool")
        result = tool.to_dict()

        assert result["name"] == "simple_tool"
        assert result["input_schema"]["type"] == "object"


class TestServerCapabilities:
    """Tests for ServerCapabilities class"""

    def test_capabilities_to_dict(self):
        """Test ServerCapabilities serialization"""
        caps = ServerCapabilities()
        result = caps.to_dict()

        assert "tools" in result
        assert result["tools"]["listChanged"] is True


class TestClientCapabilities:
    """Tests for ClientCapabilities class"""

    def test_client_capabilities_empty(self):
        """Test ClientCapabilities with no input"""
        caps = ClientCapabilities()
        assert caps.experimental == {}

    def test_client_capabilities_with_data(self):
        """Test ClientCapabilities with input data"""
        caps = ClientCapabilities({
            "experimental": {"feature": True},
            "sampling": {"enabled": True}
        })
        assert caps.experimental == {"feature": True}
        assert caps.sampling == {"enabled": True}


class TestImplementation:
    """Tests for Implementation class"""

    def test_implementation_to_dict(self):
        """Test Implementation serialization"""
        impl = Implementation(name="TestServer", version="1.0.0")
        result = impl.to_dict()

        assert result["name"] == "TestServer"
        assert result["version"] == "1.0.0"


class TestMCPManifest:
    """Tests for MCPManifest class"""

    def test_manifest_to_dict(self):
        """Test MCPManifest serialization"""
        tools = [Tool(name="tool1"), Tool(name="tool2")]
        manifest = MCPManifest(protocol_version="2024-11-05", tools=tools)
        result = manifest.to_dict()

        assert result["protocol_version"] == "2024-11-05"
        assert len(result["tools"]) == 2


class TestHandlers:
    """Tests for request handlers"""

    def test_handle_initialize_request(self):
        """Test initialize request handler"""
        request_data = {
            "id": "init-1",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "TestClient", "version": "1.0"}
            }
        }
        response = handle_initialize_request(request_data)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == "init-1"
        assert "result" in response
        assert response["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    def test_handle_ping_request(self):
        """Test ping request handler"""
        request_data = {"id": "ping-1"}
        response = handle_ping_request(request_data)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == "ping-1"
        assert response["result"] == {}


class TestExecuteTool:
    """Tests for tool execution"""

    @patch('biomed_mcpserver.pubmed_tool')
    def test_execute_pubmed_search(self, mock_pubmed):
        """Test executing pubmed_search tool"""
        mock_pubmed.search.return_value = {
            "status": "success",
            "count": 1,
            "results": [{"pmid": "123", "title": "Test"}]
        }

        request = MCPRequest(
            request_id="exec-1",
            tool_name="pubmed_search",
            parameters={"query": "test", "max_results": 5}
        )
        response = execute_tool(request)

        assert response.status == "success"
        mock_pubmed.search.assert_called_once()

    def test_execute_unknown_tool(self):
        """Test executing unknown tool"""
        request = MCPRequest(
            request_id="exec-2",
            tool_name="nonexistent_tool",
            parameters={}
        )
        response = execute_tool(request)

        assert response.status == "error"
        assert "Unknown tool" in response.error

    def test_execute_missing_required_param(self):
        """Test executing tool with missing required parameter"""
        request = MCPRequest(
            request_id="exec-3",
            tool_name="pubmed_search",
            parameters={}  # Missing 'query'
        )
        response = execute_tool(request)

        assert response.status == "error"
        assert "query" in response.error.lower()


class TestMCPTools:
    """Tests for MCP tools configuration"""

    def test_all_tools_have_names(self):
        """Test that all tools have names"""
        for tool in MCP_TOOLS:
            assert tool.name is not None
            assert len(tool.name) > 0

    def test_all_tools_have_schemas(self):
        """Test that all tools have input schemas"""
        for tool in MCP_TOOLS:
            assert tool.input_schema is not None
            assert tool.input_schema.get("type") == "object"

    def test_expected_tools_present(self):
        """Test that expected tools are present"""
        tool_names = [t.name for t in MCP_TOOLS]
        assert "pubmed_search" in tool_names
        assert "web_search" in tool_names
        assert "get_article" in tool_names
        assert "web_content" in tool_names
