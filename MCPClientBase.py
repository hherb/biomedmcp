"""
Base class for MCP clients providing shared functionality
for both HTTP and local (subprocess) communication modes.
"""
import logging
import json
import uuid
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('mcp-client-base')


@dataclass
class MCPToolResult:
    """Result from an MCP tool execution"""
    status: str  # "success" or "error"
    response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"status": self.status}
        if self.response is not None:
            result["response"] = self.response
        if self.error is not None:
            result["error"] = self.error
        return result


class MCPClientBase(ABC):
    """
    Abstract base class for MCP clients.

    Provides shared functionality for tool management, initialization,
    and request handling. Subclasses must implement the transport-specific
    methods for sending requests and notifications.
    """

    # MCP Protocol version
    PROTOCOL_VERSION = "2024-11-05"

    # Client information
    CLIENT_NAME = "BioMed-MCP-Agent"
    CLIENT_VERSION = "0.1.0"

    def __init__(self):
        """Initialize base client state"""
        self.tool_map: Dict[str, Dict[str, Any]] = {}
        self.server_capabilities: Dict[str, Any] = {}
        self.protocol_version: Optional[str] = None
        self.server_info: Optional[Dict[str, Any]] = None
        self.max_retries: int = 3
        self.retry_delay: float = 1.0  # seconds
        self.initialized: bool = False

    @abstractmethod
    def _send_request(self, method: str, **params) -> Dict[str, Any]:
        """
        Send a JSON-RPC request and return the response.

        Must be implemented by subclasses for specific transport.

        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method

        Returns:
            The JSON-RPC response as a dictionary

        Raises:
            Exception: If the request fails
        """
        pass

    @abstractmethod
    def _send_notification(self, method: str, **params) -> None:
        """
        Send a JSON-RPC notification (no response expected).

        Must be implemented by subclasses for specific transport.

        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method
        """
        pass

    def _send_request_with_retry(self, method: str, **params) -> Dict[str, Any]:
        """
        Send a request with retry logic using exponential backoff.

        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method

        Returns:
            The JSON-RPC response

        Raises:
            Exception: If all retries fail
        """
        attempts = 0
        last_error = None

        while attempts < self.max_retries:
            try:
                return self._send_request(method, **params)
            except Exception as e:
                attempts += 1
                last_error = e
                logger.warning(f"Request failed (attempt {attempts}/{self.max_retries}): {str(e)}")

                if attempts < self.max_retries:
                    # Exponential backoff
                    sleep_time = self.retry_delay * (2 ** (attempts - 1))
                    time.sleep(sleep_time)

        logger.error(f"Failed after {self.max_retries} attempts. Last error: {str(last_error)}")
        raise last_error or RuntimeError("Failed to send request after multiple attempts")

    def initialize(self) -> bool:
        """
        Initialize the connection to the MCP server.

        Returns:
            bool: True if initialization was successful, False otherwise
        """
        try:
            # Create initialize request parameters
            initialize_params = {
                "protocolVersion": self.PROTOCOL_VERSION,
                "clientInfo": {
                    "name": self.CLIENT_NAME,
                    "version": self.CLIENT_VERSION
                },
                "capabilities": {}
            }

            logger.info("Initializing connection to MCP server...")
            response = self._send_request_with_retry("initialize", **initialize_params)

            if "result" not in response:
                logger.error("Invalid initialize response from server")
                return False

            # Extract server information
            result = response["result"]
            self.protocol_version = result.get("protocolVersion")
            self.server_capabilities = result.get("capabilities", {})
            self.server_info = result.get("serverInfo", {})
            instructions = result.get("instructions", "")

            server_name = self.server_info.get('name', 'Unknown')
            server_version = self.server_info.get('version', '')
            logger.info(f"Connected to MCP server: {server_name} {server_version}")
            logger.info(f"Protocol version: {self.protocol_version}")

            if instructions:
                logger.debug(f"Server instructions: {instructions}")

            # Send initialized notification
            self._send_notification("notifications/initialized")

            # Fetch tools list
            self._fetch_tools()

            self.initialized = True
            return True

        except Exception as e:
            logger.error(f"Failed to initialize MCP connection: {str(e)}")
            logger.error("Troubleshooting tips:")
            logger.error("  1. Ensure the MCP server is running")
            logger.error("  2. Check the server URL/connection settings")
            logger.error("  3. Verify network connectivity")
            return False

    def _fetch_tools(self) -> None:
        """Fetch and store the MCP tools list"""
        try:
            logger.debug("Fetching tools list from the server")
            response = self._send_request_with_retry("tools/list")

            if not isinstance(response, dict) or "result" not in response:
                logger.error("Invalid response format received from server")
                self.tool_map = {}
                return

            tools = response["result"].get("tools", [])
            logger.debug(f"Received {len(tools)} tools from server")

            # Build a tool map for easy access
            self.tool_map = {}
            for tool in tools:
                if isinstance(tool, dict) and "name" in tool:
                    self.tool_map[tool["name"]] = tool

            logger.info(f"Fetched {len(self.tool_map)} tools from MCP server")
            logger.debug(f"Available tools: {list(self.tool_map.keys())}")

        except Exception as e:
            logger.error(f"Failed to fetch MCP tools list: {str(e)}")
            self.tool_map = {}

    def ping(self) -> bool:
        """
        Send a ping to check if the server is alive.

        Returns:
            bool: True if server responded, False otherwise
        """
        try:
            self._send_request_with_retry("ping")
            return True
        except Exception as e:
            logger.error(f"Ping failed: {str(e)}")
            return False

    def execute_tool(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        input_value: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute a tool via the MCP protocol.

        Args:
            tool_name: Name of the tool to execute
            parameters: Tool parameters
            input_value: Optional input value for the tool

        Returns:
            Dict containing status and response or error
        """
        if not self.initialized:
            logger.warning("Attempting to execute tool before initialization")
            if not self.initialize():
                return {
                    "status": "error",
                    "error": "Failed to initialize connection to MCP server"
                }

        try:
            # Verify the tool exists
            if tool_name not in self.tool_map:
                logger.warning(f"Unknown tool: {tool_name}")
                # Try to refresh tools list
                self._fetch_tools()
                if tool_name not in self.tool_map:
                    available_tools = list(self.tool_map.keys())
                    return {
                        "status": "error",
                        "error": f"Unknown tool: '{tool_name}'. Available tools: {available_tools}"
                    }

            # Call the tool
            response = self._send_request_with_retry(
                "tools/call",
                name=tool_name,
                arguments=parameters
            )

            # Parse the result
            result = response.get("result", {})

            # Check for tool error
            if result.get("isError", False):
                content = result.get("content", [])
                error_text = self._extract_text_content(content)
                return {
                    "status": "error",
                    "error": error_text or "Tool execution failed"
                }

            # Extract text content from the result
            content = result.get("content", [])
            text_content = self._extract_text_content(content)

            # Try to parse the text content as JSON
            try:
                parsed_content = json.loads(text_content)
                return {
                    "status": "success",
                    "response": parsed_content
                }
            except json.JSONDecodeError:
                # Return as raw text if not valid JSON
                return {
                    "status": "success",
                    "response": {"text": text_content}
                }

        except Exception as e:
            logger.error(f"Error executing tool '{tool_name}': {str(e)}")
            logger.debug(f"Tool parameters were: {parameters}")
            return {
                "status": "error",
                "error": f"Error executing tool '{tool_name}': {str(e)}. Check logs for details."
            }

    def _extract_text_content(self, content: List[Dict[str, Any]]) -> str:
        """
        Extract text content from MCP content array.

        Args:
            content: List of content items from MCP response

        Returns:
            Concatenated text content
        """
        text_parts = []
        for item in content:
            if item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        return "".join(text_parts)

    def get_tool_names(self) -> List[str]:
        """
        Get list of available tool names.

        Returns:
            List of tool names
        """
        return list(self.tool_map.keys())

    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific tool.

        Args:
            tool_name: Name of the tool

        Returns:
            Tool information dict or None if not found
        """
        return self.tool_map.get(tool_name)
