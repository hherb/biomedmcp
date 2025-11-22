"""
Tests for WebTools module
"""
import pytest
from unittest.mock import Mock, patch
import requests

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from WebTools import WebSearchTool, WebContentTool


class TestWebSearchTool:
    """Tests for WebSearchTool class"""

    @patch('WebTools.requests.get')
    def test_websearch_success(self, mock_get, mock_web_search_html):
        """Test successful web search"""
        mock_resp = Mock()
        mock_resp.text = mock_web_search_html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        results = WebSearchTool.websearch("test query", max_results=5)

        assert isinstance(results, list)
        assert len(results) <= 5

    @patch('WebTools.requests.get')
    def test_websearch_empty_results(self, mock_get):
        """Test web search with no results"""
        mock_resp = Mock()
        mock_resp.text = "<html><body></body></html>"
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        results = WebSearchTool.websearch("nonexistent query")

        assert isinstance(results, list)
        assert len(results) == 0

    @patch('WebTools.requests.get')
    def test_websearch_request_error(self, mock_get):
        """Test web search handles request errors"""
        mock_get.side_effect = requests.exceptions.RequestException("Network error")

        results = WebSearchTool.websearch("test query")

        assert results == []

    @patch('WebTools.requests.get')
    def test_websearch_filters_social_media(self, mock_get):
        """Test that social media URLs are filtered out"""
        html = """
        <html><body>
            <div class="result">
                <a class="result__a" href="/url?uddg=https%3A%2F%2Fyoutube.com%2Fvideo">YouTube Video</a>
            </div>
            <div class="result">
                <a class="result__a" href="/url?uddg=https%3A%2F%2Fexample.com%2Farticle">Good Article</a>
            </div>
        </body></html>
        """
        mock_resp = Mock()
        mock_resp.text = html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        results = WebSearchTool.websearch("test query")

        # YouTube should be filtered out
        urls = [r.get("url", "") for r in results]
        assert not any("youtube.com" in url for url in urls)

    @patch('WebTools.requests.get')
    def test_websearch_respects_max_results(self, mock_get):
        """Test that max_results is respected"""
        html = """
        <html><body>
            <div class="result"><a class="result__a" href="/url?uddg=https%3A%2F%2Fexample1.com">Result 1</a></div>
            <div class="result"><a class="result__a" href="/url?uddg=https%3A%2F%2Fexample2.com">Result 2</a></div>
            <div class="result"><a class="result__a" href="/url?uddg=https%3A%2F%2Fexample3.com">Result 3</a></div>
            <div class="result"><a class="result__a" href="/url?uddg=https%3A%2F%2Fexample4.com">Result 4</a></div>
            <div class="result"><a class="result__a" href="/url?uddg=https%3A%2F%2Fexample5.com">Result 5</a></div>
        </body></html>
        """
        mock_resp = Mock()
        mock_resp.text = html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        results = WebSearchTool.websearch("test", max_results=2)

        assert len(results) <= 2


class TestWebContentTool:
    """Tests for WebContentTool class"""

    @patch('WebTools.requests.get')
    def test_webget_success(self, mock_get, mock_web_content_html):
        """Test successful content retrieval"""
        mock_resp = Mock()
        mock_resp.text = mock_web_content_html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        content = WebContentTool.webget("https://example.com/article")

        assert isinstance(content, str)
        assert "Test Page" in content
        assert "Main Heading" in content

    @patch('WebTools.requests.get')
    def test_webget_truncates_long_content(self, mock_get):
        """Test that long content is truncated"""
        long_html = f"""
        <html>
            <head><title>Test</title></head>
            <body><main><p>{'x' * 5000}</p></main></body>
        </html>
        """
        mock_resp = Mock()
        mock_resp.text = long_html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        content = WebContentTool.webget("https://example.com", max_length=500)

        assert len(content) <= 500 + len("... [content truncated]")
        assert "[content truncated]" in content

    @patch('WebTools.requests.get')
    def test_webget_request_error(self, mock_get):
        """Test webget handles request errors"""
        mock_get.side_effect = requests.exceptions.RequestException("Timeout")

        content = WebContentTool.webget("https://example.com")

        assert "Error" in content
        assert "Timeout" in content

    @patch('WebTools.requests.get')
    def test_webget_extracts_paragraphs(self, mock_get):
        """Test that paragraphs are extracted correctly"""
        html = """
        <html>
            <head><title>Test</title></head>
            <body>
                <main>
                    <p>First paragraph with enough text to pass the filter.</p>
                    <p>Second paragraph with enough text to pass the filter.</p>
                </main>
            </body>
        </html>
        """
        mock_resp = Mock()
        mock_resp.text = html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        content = WebContentTool.webget("https://example.com")

        assert "First paragraph" in content
        assert "Second paragraph" in content

    @patch('WebTools.requests.get')
    def test_webget_removes_nav_footer(self, mock_get):
        """Test that nav and footer elements are removed"""
        html = """
        <html>
            <head><title>Test</title></head>
            <body>
                <nav>Navigation menu</nav>
                <main><p>Main content that should appear in the output.</p></main>
                <footer>Footer content</footer>
            </body>
        </html>
        """
        mock_resp = Mock()
        mock_resp.text = html
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        content = WebContentTool.webget("https://example.com")

        assert "Main content" in content
        # Nav and footer should be removed
        assert "Navigation menu" not in content
        assert "Footer content" not in content
