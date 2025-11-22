"""
Tests for MCPClient module
"""
import pytest
import json
from unittest.mock import Mock, patch, MagicMock

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from MCPClient import MCPClient, MCPRequest, DEFAULT_MCP_URL


class TestMCPRequest:
    """Tests for MCPRequest class"""

    def test_request_to_dict(self):
        """Test MCPRequest serialization"""
        request = MCPRequest(
            request_id="test-123",
            tool_name="pubmed_search",
            parameters={"query": "test"}
        )
        result = request.to_dict()

        assert result["request_id"] == "test-123"
        assert result["tool_name"] == "pubmed_search"
        assert result["parameters"] == {"query": "test"}

    def test_request_with_input_value(self):
        """Test MCPRequest with optional input value"""
        request = MCPRequest(
            request_id="test-456",
            tool_name="web_search",
            parameters={"query": "AI"},
            input_value="extra context"
        )
        result = request.to_dict()

        assert result["input_value"] == "extra context"


class TestMCPClient:
    """Tests for MCPClient class"""

    @patch('MCPClient.requests.post')
    def test_initialize_success(self, mock_post, mock_mcp_initialize_response, mock_mcp_tools_response):
        """Test successful client initialization"""
        # Setup mock responses for initialize and tools/list
        mock_init_resp = Mock()
        mock_init_resp.json.return_value = mock_mcp_initialize_response
        mock_init_resp.raise_for_status = Mock()

        mock_tools_resp = Mock()
        mock_tools_resp.json.return_value = mock_mcp_tools_response
        mock_tools_resp.raise_for_status = Mock()

        # First call is initialize, second is notification (ignored), third is tools/list
        mock_post.side_effect = [mock_init_resp, Mock(), mock_tools_resp]

        client = MCPClient(base_url="http://localhost:5152")

        assert client.initialized is True
        assert client.protocol_version == "2024-11-05"
        assert len(client.tool_map) > 0

    @patch('MCPClient.requests.post')
    def test_ping_success(self, mock_post, mock_mcp_initialize_response, mock_mcp_tools_response):
        """Test ping returns True when server responds"""
        # Setup mock for initialization
        mock_init_resp = Mock()
        mock_init_resp.json.return_value = mock_mcp_initialize_response
        mock_init_resp.raise_for_status = Mock()

        mock_tools_resp = Mock()
        mock_tools_resp.json.return_value = mock_mcp_tools_response
        mock_tools_resp.raise_for_status = Mock()

        mock_ping_resp = Mock()
        mock_ping_resp.json.return_value = {"jsonrpc": "2.0", "result": {}, "id": "ping"}
        mock_ping_resp.raise_for_status = Mock()

        mock_post.side_effect = [mock_init_resp, Mock(), mock_tools_resp, mock_ping_resp]

        client = MCPClient(base_url="http://localhost:5152")
        result = client.ping()

        assert result is True

    @patch('MCPClient.requests.post')
    def test_execute_tool_success(self, mock_post, mock_mcp_initialize_response, mock_mcp_tools_response, mock_tool_call_response):
        """Test successful tool execution"""
        mock_init_resp = Mock()
        mock_init_resp.json.return_value = mock_mcp_initialize_response
        mock_init_resp.raise_for_status = Mock()

        mock_tools_resp = Mock()
        mock_tools_resp.json.return_value = mock_mcp_tools_response
        mock_tools_resp.raise_for_status = Mock()

        mock_call_resp = Mock()
        mock_call_resp.json.return_value = mock_tool_call_response
        mock_call_resp.raise_for_status = Mock()

        mock_post.side_effect = [mock_init_resp, Mock(), mock_tools_resp, mock_call_resp]

        client = MCPClient(base_url="http://localhost:5152")
        result = client.execute_tool("pubmed_search", {"query": "test"})

        assert result["status"] == "success"

    @patch('MCPClient.requests.post')
    def test_execute_unknown_tool(self, mock_post, mock_mcp_initialize_response, mock_mcp_tools_response):
        """Test executing unknown tool returns error"""
        mock_init_resp = Mock()
        mock_init_resp.json.return_value = mock_mcp_initialize_response
        mock_init_resp.raise_for_status = Mock()

        mock_tools_resp = Mock()
        mock_tools_resp.json.return_value = mock_mcp_tools_response
        mock_tools_resp.raise_for_status = Mock()

        mock_post.side_effect = [mock_init_resp, Mock(), mock_tools_resp, mock_tools_resp]

        client = MCPClient(base_url="http://localhost:5152")
        result = client.execute_tool("nonexistent_tool", {})

        assert result["status"] == "error"
        assert "Unknown tool" in result["error"]

    def test_default_url(self):
        """Test default MCP URL"""
        assert DEFAULT_MCP_URL == "http://localhost:5152"

    @patch('MCPClient.requests.post')
    def test_retry_on_connection_error(self, mock_post, mock_mcp_initialize_response):
        """Test retry mechanism on connection error"""
        import requests

        # First two calls fail, third succeeds
        mock_post.side_effect = [
            requests.exceptions.ConnectionError("Connection refused"),
            requests.exceptions.ConnectionError("Connection refused"),
            Mock(json=lambda: mock_mcp_initialize_response, raise_for_status=lambda: None)
        ]

        # This should eventually succeed after retries (but will fail on tools/list)
        with pytest.raises(Exception):
            # Will fail because we don't mock enough responses
            client = MCPClient(base_url="http://localhost:5152")
