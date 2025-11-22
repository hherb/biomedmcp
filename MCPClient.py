"""
Framework-free implementation of a basic MCP client
using the requests library for HTTP communication.

This module provides an HTTP-based MCP client that communicates
with an MCP server over HTTP/JSON-RPC.
"""
import logging
import json
import uuid
import requests
import sseclient
from typing import Dict, Any, Optional, Generator

from MCPClientBase import MCPClientBase

# Configure logging
logger = logging.getLogger('mcp-client')

DEFAULT_MCP_URL = "http://localhost:5152"


# Keep MCPRequest for backward compatibility
class MCPRequest:
    """Represents an MCP request to the server (legacy compatibility)"""
    def __init__(
        self,
        request_id: str,
        tool_name: str,
        parameters: Dict[str, Any],
        input_value: Optional[str] = None
    ):
        self.request_id = request_id
        self.tool_name = tool_name
        self.parameters = parameters
        self.input_value = input_value

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "request_id": self.request_id,
            "tool_name": self.tool_name,
            "parameters": self.parameters
        }
        if self.input_value is not None:
            result["input_value"] = self.input_value
        return result


class MCPClient(MCPClientBase):
    """
    MCP Client for communicating with an MCP server using HTTP/JSON-RPC.

    This client connects to an MCP server running in network mode and
    communicates using HTTP requests with JSON-RPC protocol.
    """

    def __init__(self, base_url: str = DEFAULT_MCP_URL):
        """
        Initialize the HTTP-based MCP client.

        Args:
            base_url: Base URL for the MCP server (default: http://localhost:5152)
        """
        super().__init__()
        self.base_url = base_url
        self.initialize()  # Perform initialization immediately

    def _send_notification(self, method: str, **params) -> None:
        """
        Send a JSON-RPC notification (no response expected)
        
        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method
        """
        try:
            # Create a proper JSON-RPC notification object
            notification_data = {
                "jsonrpc": "2.0",
                "method": method,
                "params": params if params else {}
            }
            
            # Send the notification directly
            logger.debug(f"Sending JSON-RPC notification: {method}")
            
            headers = {"Content-Type": "application/json"}
            requests.post(
                f"{self.base_url}/jsonrpc", 
                headers=headers,
                json=notification_data,
                timeout=5
            )
            
        except Exception as e:
            logger.warning(f"Error sending notification {method}: {str(e)}")
            # We don't raise an exception for notifications

    def _send_request(self, method: str, **params) -> Dict[str, Any]:
        """
        Send a JSON-RPC request over HTTP.

        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method

        Returns:
            The JSON-RPC response

        Raises:
            Exception: If the request fails
        """
        request_data = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params if params else {},
            "id": str(uuid.uuid4())
        }

        logger.debug(f"Sending HTTP JSON-RPC request: {method}")

        headers = {"Content-Type": "application/json"}
        response = requests.post(
            f"{self.base_url}/jsonrpc",
            headers=headers,
            json=request_data,
            timeout=30
        )
        response.raise_for_status()

        response_data = response.json()

        # Check for errors in the JSON-RPC response
        if "error" in response_data:
            error = response_data["error"]
            raise RuntimeError(f"JSON-RPC error: {error.get('message', 'Unknown error')}")

        return response_data

    def _stream_request(self, method: str, **params) -> Any:
        """
        Send a JSON-RPC request and handle streaming responses via SSE.

        Args:
            method: The JSON-RPC method to call
            params: Parameters for the method

        Returns:
            Generator yielding streamed data
        """
        try:
            # Create a proper JSON-RPC request object
            request_data = {
                "jsonrpc": "2.0",
                "method": method,
                "params": params if params else {},
                "id": str(uuid.uuid4())
            }

            headers = {"Content-Type": "application/json"}
            response = requests.post(
                f"{self.base_url}/jsonrpc",
                headers=headers,
                json=request_data,
                stream=True,
                timeout=30
            )

            # Use sseclient to handle the streaming response
            client = sseclient.SSEClient(response)
            for event in client.events():
                yield event.data

        except Exception as e:
            logger.error(f"Error in streaming request: {str(e)}")
            raise RuntimeError(f"Streaming request failed: {str(e)}")

    def execute_tool_stream(self, tool_name: str, parameters: Dict[str, Any]) -> Generator:
        """
        Execute a tool via the MCP protocol using JSON-RPC with streaming support.

        Args:
            tool_name: Name of the tool to execute
            parameters: Tool parameters

        Returns:
            Generator yielding streamed data
        """
        if not self.initialized:
            logger.warning("Attempting to execute tool before initialization")
            if not self.initialize():
                raise RuntimeError("Failed to initialize connection to MCP server")

        # Verify the tool exists
        if tool_name not in self.tool_map:
            logger.warning(f"Unknown tool: {tool_name}")
            self._fetch_tools()
            if tool_name not in self.tool_map:
                raise ValueError(f"Unknown tool: {tool_name}")

        # Stream the tool execution
        return self._stream_request("tools/call", name=tool_name, arguments=parameters)