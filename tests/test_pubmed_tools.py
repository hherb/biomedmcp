"""
Tests for PubMedTools module
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import requests

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PubMedTools import PubMedSearchTool, QueryOptimizationTool


class TestPubMedSearchTool:
    """Tests for PubMedSearchTool class"""

    def test_init_without_api_key(self):
        """Test initialization without API key"""
        tool = PubMedSearchTool()
        assert tool.api_key is None
        assert tool.params == {}

    def test_init_with_api_key(self):
        """Test initialization with API key"""
        tool = PubMedSearchTool(api_key="test_key")
        assert tool.api_key == "test_key"
        assert tool.params == {"api_key": "test_key"}

    @patch('PubMedTools.requests.get')
    def test_search_success(self, mock_get, mock_pubmed_search_response, mock_pubmed_summary_response):
        """Test successful PubMed search"""
        # Setup mock responses
        mock_search_resp = Mock()
        mock_search_resp.json.return_value = mock_pubmed_search_response
        mock_search_resp.raise_for_status = Mock()

        mock_summary_resp = Mock()
        mock_summary_resp.json.return_value = mock_pubmed_summary_response
        mock_summary_resp.raise_for_status = Mock()

        # Mock abstract fetch
        mock_abstract_resp = Mock()
        mock_abstract_resp.content = b'<PubmedArticleSet></PubmedArticleSet>'
        mock_abstract_resp.raise_for_status = Mock()

        mock_get.side_effect = [mock_search_resp, mock_summary_resp, mock_abstract_resp, mock_abstract_resp]

        tool = PubMedSearchTool()
        result = tool.search("AI medicine", max_results=2)

        assert result["status"] == "success"
        assert result["count"] == 2
        assert len(result["results"]) == 2

    @patch('PubMedTools.requests.get')
    def test_search_no_results(self, mock_get):
        """Test PubMed search with no results"""
        mock_resp = Mock()
        mock_resp.json.return_value = {
            "esearchresult": {
                "count": "0",
                "idlist": []
            }
        }
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        tool = PubMedSearchTool()
        result = tool.search("nonexistent query xyz123")

        assert result["status"] == "success"
        assert result["count"] == 0
        assert result["results"] == []

    @patch('PubMedTools.requests.get')
    def test_search_request_error(self, mock_get):
        """Test PubMed search handles request errors"""
        mock_get.side_effect = requests.exceptions.RequestException("Connection error")

        tool = PubMedSearchTool()
        result = tool.search("test query")

        assert result["status"] == "error"
        assert "Connection error" in result["message"]

    @patch('PubMedTools.requests.get')
    def test_fetch_article_details_empty_list(self, mock_get):
        """Test fetch_article_details with empty list"""
        tool = PubMedSearchTool()
        result = tool.fetch_article_details([])
        assert result == []

    @patch('PubMedTools.requests.get')
    def test_fetch_abstract_success(self, mock_get, mock_pubmed_abstract_xml):
        """Test successful abstract fetch"""
        mock_resp = Mock()
        mock_resp.content = mock_pubmed_abstract_xml
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        tool = PubMedSearchTool()
        result = tool.fetch_abstract("12345678")

        assert result is not None
        assert "AI in medicine" in result

    @patch('PubMedTools.requests.get')
    def test_fetch_abstract_not_available(self, mock_get):
        """Test abstract fetch when not available"""
        mock_resp = Mock()
        mock_resp.content = b'<PubmedArticleSet></PubmedArticleSet>'
        mock_resp.raise_for_status = Mock()
        mock_get.return_value = mock_resp

        tool = PubMedSearchTool()
        result = tool.fetch_abstract("12345678")

        assert result is None


class TestQueryOptimizationTool:
    """Tests for QueryOptimizationTool class"""

    def test_get_pubmed_query_crafting_prompt(self):
        """Test query crafting prompt generation"""
        question = "What are treatments for diabetes?"
        prompt = QueryOptimizationTool.get_pubmed_query_crafting_prompt(question)

        assert isinstance(prompt, str)
        assert question in prompt
        assert "PubMed" in prompt
        assert "MeSH" in prompt

    def test_prompt_contains_syntax_guidance(self):
        """Test that prompt contains PubMed syntax guidance"""
        prompt = QueryOptimizationTool.get_pubmed_query_crafting_prompt("test question")

        # Check for key syntax elements
        assert "[mesh]" in prompt
        assert "[tiab]" in prompt
        assert "AND" in prompt
        assert "OR" in prompt

    def test_prompt_contains_example(self):
        """Test that prompt contains an example"""
        prompt = QueryOptimizationTool.get_pubmed_query_crafting_prompt("test")

        assert "Example:" in prompt or "EXAMPLE:" in prompt
