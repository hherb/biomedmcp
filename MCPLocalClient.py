"""
Framework-free implementation of a basic MCP client for local mode
using subprocess and stdin/stdout communication instead of HTTP.

This module provides a local MCP client that communicates with an MCP
server via subprocess stdin/stdout instead of network requests.
"""
import logging
import json
import uuid
import time
import subprocess
import threading
import queue
import os
from typing import Dict, Any, Optional

from MCPClientBase import MCPClientBase

# Configure logging
logger = logging.getLogger('mcp-local-client')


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


class MCPLocalClient(MCPClientBase):
    """
    MCP Client for communicating with an MCP server in local mode
    using subprocess and stdin/stdout communication instead of HTTP.

    This client starts the MCP server as a subprocess and communicates
    via stdin/stdout using JSON-RPC messages.
    """

    def __init__(self, server_path: str = None, python_executable: str = "python"):
        """
        Initialize the MCP Local Client.

        Args:
            server_path: Path to the MCP server script. If None, will use default path
            python_executable: Python executable to use for launching the server
        """
        super().__init__()
        self.server_path = server_path or os.path.join(os.path.dirname(__file__), "biomed_mcpserver.py")
        self.python_executable = python_executable
        self.server_process = None
        self.response_queue = queue.Queue()
        self.response_map: Dict[str, Dict] = {}  # Map request IDs to responses
        self.reader_thread = None

        # Start the server
        self._start_server()

        # Initialize the connection
        self.initialize()
        
    def _start_server(self) -> None:
        """Start the MCP server as a subprocess communicating via stdin/stdout"""
        try:
            logger.info(f"Starting MCP server from {self.server_path} in local mode")
            # Start the server process
            self.server_process = subprocess.Popen(
                [self.python_executable, self.server_path, "--mode", "local"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1  # Line-buffered
            )
            
            # Start a thread to read server responses
            self.reader_thread = threading.Thread(
                target=self._read_server_output,
                daemon=True
            )
            self.reader_thread.start()
            
            # Start a thread to read server stderr
            stderr_thread = threading.Thread(
                target=self._read_server_stderr,
                daemon=True
            )
            stderr_thread.start()
            
            logger.info("MCP server started in local mode")
        except Exception as e:
            logger.error(f"Failed to start MCP server: {str(e)}")
            raise RuntimeError(f"Failed to start MCP server: {str(e)}")
            
    def _read_server_output(self) -> None:
        """Read and process server responses from stdout"""
        while self.server_process and self.server_process.poll() is None:
            try:
                # Read a line from the server's stdout
                line = self.server_process.stdout.readline()
                if not line:
                    # End of file - server closed stdout
                    logger.warning("Server stdout closed")
                    break
                    
                # Parse the JSON response
                try:
                    response = json.loads(line)
                    logger.debug(f"Received response: {response}")
                    
                    # Get the request ID
                    request_id = response.get("id")
                    if request_id:
                        # Store the response in the map
                        self.response_map[request_id] = response
                        # Signal that a response is available
                        self.response_queue.put(request_id)
                    else:
                        # Handle notifications (no ID)
                        logger.debug(f"Received notification: {response}")
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON response from server: {line}")
            except Exception as e:
                logger.error(f"Error reading server output: {str(e)}")
                
        logger.info("Server output reader thread exiting")
    
    def _read_server_stderr(self) -> None:
        """Read and log server stderr output"""
        while self.server_process and self.server_process.poll() is None:
            try:
                # Read a line from the server's stderr
                line = self.server_process.stderr.readline()
                if not line:
                    # End of file - server closed stderr
                    break
                    
                # Log the server's stderr output
                logger.debug(f"Server stderr: {line.strip()}")
            except Exception as e:
                logger.error(f"Error reading server stderr: {str(e)}")
                
        logger.info("Server stderr reader thread exiting")
            
    def __del__(self):
        """Clean up resources when the client is destroyed"""
        self.close()
        
    def close(self) -> None:
        """Close the connection to the MCP server and terminate the subprocess"""
        try:
            if self.server_process:
                logger.info("Terminating MCP server process")
                # Close stdin to signal the server to exit
                if self.server_process.stdin:
                    self.server_process.stdin.close()
                    
                # Wait for a short time for the process to exit
                for _ in range(10):
                    if self.server_process.poll() is not None:
                        break
                    time.sleep(0.1)
                    
                # If still running, terminate
                if self.server_process.poll() is None:
                    self.server_process.terminate()
                    self.server_process.wait(timeout=2)
                    
                # Force kill if still running
                if self.server_process.poll() is None:
                    self.server_process.kill()
                    
                self.server_process = None
        except Exception as e:
            logger.error(f"Error closing MCP server: {str(e)}")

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
            
            # Send the notification directly via stdin
            logger.debug(f"Sending JSON-RPC notification: {method}")
            
            # Write the notification to the server's stdin
            json_str = json.dumps(notification_data) + "\n"
            self.server_process.stdin.write(json_str)
            self.server_process.stdin.flush()
            
        except Exception as e:
            logger.warning(f"Error sending notification {method}: {str(e)}")
            # We don't raise an exception for notifications

    def _send_request(self, method: str, **params) -> Dict[str, Any]:
        """
        Send a JSON-RPC request via stdin/stdout.

        Args:
            method: The JSON-RPC method to call
            **params: Parameters for the method

        Returns:
            The JSON-RPC response

        Raises:
            Exception: If the request fails or times out
        """
        # Generate a unique request ID
        request_id = str(uuid.uuid4())

        # Create a proper JSON-RPC request object
        request_data = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params if params else {},
            "id": request_id
        }

        logger.debug(f"Sending JSON-RPC request: {method} (id: {request_id})")

        # Write the request to the server's stdin
        json_str = json.dumps(request_data) + "\n"
        self.server_process.stdin.write(json_str)
        self.server_process.stdin.flush()

        # Wait for the response
        wait_time = 30  # seconds
        start_time = time.time()

        while time.time() - start_time < wait_time:
            # Check if the response is already in the map
            if request_id in self.response_map:
                return self.response_map.pop(request_id)

            # Wait for a notification from the reader thread
            try:
                received_id = self.response_queue.get(timeout=1.0)
                if received_id == request_id:
                    return self.response_map.pop(request_id)
            except queue.Empty:
                # No response yet, continue waiting
                pass

            # Check if the server process is still alive
            if self.server_process.poll() is not None:
                raise RuntimeError(f"Server process exited with code {self.server_process.returncode}")

        # If we get here, the wait timed out
        raise TimeoutError(f"Timeout waiting for response to {method} request")

