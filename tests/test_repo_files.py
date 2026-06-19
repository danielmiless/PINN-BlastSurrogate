"""Smoke tests for repository hygiene and documentation files.

Validates that .gitignore, LICENSE, CONTRIBUTING.md, and README.md contain
required patterns and sections as specified in the design document.

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 7.1, 7.2, 7.3, 7.4
"""

import re
from pathlib import Path

import pytest

# Project root directory
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# .gitignore tests (Requirements 7.1, 7.4)
# ---------------------------------------------------------------------------


class TestGitignore:
    """Verify .gitignore contains required patterns and does not exclude source files."""

    @pytest.fixture()
    def gitignore_content(self) -> str:
        path = ROOT / ".gitignore"
        assert path.exists(), ".gitignore file must exist at project root"
        return path.read_text()

    @pytest.mark.parametrize(
        "pattern",
        [
            "__pycache__/",
            "*.pyc",
            "venv/",
            ".venv/",
            ".vscode/",
            ".idea/",
            "checkpoints/",
            "logs/",
            ".hypothesis/",
            "*.egg-info/",
            ".DS_Store",
            "Thumbs.db",
            "dist/",
            "build/",
        ],
    )
    def test_contains_required_pattern(self, gitignore_content: str, pattern: str):
        """Each required ignore pattern must be present in .gitignore."""
        assert pattern in gitignore_content, (
            f".gitignore is missing required pattern: {pattern}"
        )

    @pytest.mark.parametrize(
        "excluded_pattern",
        [
            "*.py",
            "*.toml",
            "*.md",
            "*.ipynb",
        ],
    )
    def test_does_not_exclude_source_files(
        self, gitignore_content: str, excluded_pattern: str
    ):
        """Source, config, and doc file patterns must NOT appear as ignore rules.

        We check that the pattern does not appear as a standalone line
        (allowing it inside comments or as part of other patterns like *.pyc).
        """
        lines = gitignore_content.splitlines()
        for line in lines:
            stripped = line.strip()
            # Skip comments and empty lines
            if stripped.startswith("#") or not stripped:
                continue
            # The exact pattern should not be a standalone ignore rule
            assert stripped != excluded_pattern, (
                f".gitignore must NOT exclude {excluded_pattern} as a standalone rule"
            )


# ---------------------------------------------------------------------------
# LICENSE tests (Requirement 7.2)
# ---------------------------------------------------------------------------


class TestLicense:
    """Verify LICENSE contains MIT text and copyright line."""

    @pytest.fixture()
    def license_content(self) -> str:
        path = ROOT / "LICENSE"
        assert path.exists(), "LICENSE file must exist at project root"
        return path.read_text()

    def test_contains_mit(self, license_content: str):
        """LICENSE must contain the word 'MIT'."""
        assert "MIT" in license_content, "LICENSE must contain 'MIT'"

    def test_contains_copyright_line(self, license_content: str):
        """LICENSE must contain a copyright line with a year."""
        # Match patterns like "Copyright (c) 2025" or "Copyright 2025"
        assert re.search(r"Copyright\s.*\d{4}", license_content), (
            "LICENSE must contain a copyright line with a year"
        )


# ---------------------------------------------------------------------------
# CONTRIBUTING.md tests (Requirement 7.3)
# ---------------------------------------------------------------------------


class TestContributing:
    """Verify CONTRIBUTING.md contains required sections and references."""

    @pytest.fixture()
    def contributing_content(self) -> str:
        path = ROOT / "CONTRIBUTING.md"
        assert path.exists(), "CONTRIBUTING.md file must exist at project root"
        return path.read_text()

    def test_contains_development_setup_section(self, contributing_content: str):
        """Must have a development setup section."""
        lower = contributing_content.lower()
        assert "development setup" in lower or "dev setup" in lower, (
            "CONTRIBUTING.md must contain a development setup section"
        )

    def test_contains_running_tests_section(self, contributing_content: str):
        """Must have a section about running tests."""
        lower = contributing_content.lower()
        assert "running tests" in lower or "run tests" in lower or "test suite" in lower, (
            "CONTRIBUTING.md must contain a section about running tests"
        )

    def test_contains_code_style_section(self, contributing_content: str):
        """Must have a code style section."""
        lower = contributing_content.lower()
        assert "code style" in lower or "coding style" in lower or "style guide" in lower, (
            "CONTRIBUTING.md must contain a code style section"
        )

    def test_contains_pull_request_section(self, contributing_content: str):
        """Must have a pull request process section."""
        lower = contributing_content.lower()
        assert "pull request" in lower, (
            "CONTRIBUTING.md must contain a pull request process section"
        )

    def test_mentions_dev_install_command(self, contributing_content: str):
        """Must mention a dev install command like pip install -e .[dev]."""
        assert 'pip install -e' in contributing_content, (
            'CONTRIBUTING.md must mention pip install -e for dev installation'
        )

    def test_mentions_pytest(self, contributing_content: str):
        """Must mention pytest for running tests."""
        assert "pytest" in contributing_content, (
            "CONTRIBUTING.md must mention pytest"
        )


# ---------------------------------------------------------------------------
# README.md tests (Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 6.6)
# ---------------------------------------------------------------------------


class TestReadme:
    """Verify README.md contains all required sections."""

    @pytest.fixture()
    def readme_content(self) -> str:
        path = ROOT / "README.md"
        assert path.exists(), "README.md file must exist at project root"
        return path.read_text()

    def test_contains_project_title(self, readme_content: str):
        """Must contain a project title (Requirement 6.1)."""
        # Should have a top-level heading
        assert re.search(r"^#\s+\S+", readme_content, re.MULTILINE), (
            "README.md must contain a project title as a top-level heading"
        )

    def test_contains_python_badge(self, readme_content: str):
        """Must contain a Python version badge (Requirement 6.1)."""
        lower = readme_content.lower()
        assert "python" in lower and "badge" in lower or "img.shields.io" in readme_content, (
            "README.md must contain a Python version badge"
        )

    def test_contains_license_badge(self, readme_content: str):
        """Must contain a license badge (Requirement 6.1)."""
        assert "License" in readme_content and "img.shields.io" in readme_content, (
            "README.md must contain a license badge"
        )

    def test_contains_architecture_section(self, readme_content: str):
        """Must contain an Architecture section (Requirement 6.2)."""
        lower = readme_content.lower()
        assert "architecture" in lower or "## architecture" in lower, (
            "README.md must contain an Architecture section"
        )

    def test_contains_mermaid_diagram(self, readme_content: str):
        """Must contain a mermaid diagram in the architecture section (Requirement 6.2)."""
        assert "```mermaid" in readme_content, (
            "README.md must contain a mermaid diagram"
        )

    def test_contains_installation_section(self, readme_content: str):
        """Must contain an Installation section (Requirement 6.3)."""
        lower = readme_content.lower()
        assert "## installation" in lower, (
            "README.md must contain an Installation section"
        )

    def test_installation_has_clone_command(self, readme_content: str):
        """Installation section must include git clone command (Requirement 6.3)."""
        assert "git clone" in readme_content, (
            "README.md installation section must include a git clone command"
        )

    def test_installation_has_venv_command(self, readme_content: str):
        """Installation section must include venv creation (Requirement 6.3)."""
        assert "venv" in readme_content, (
            "README.md installation section must include venv instructions"
        )

    def test_installation_has_pip_install(self, readme_content: str):
        """Installation section must include pip install (Requirement 6.3)."""
        assert "pip install" in readme_content, (
            "README.md installation section must include pip install command"
        )

    def test_contains_usage_section(self, readme_content: str):
        """Must contain a Usage section (Requirement 6.4)."""
        lower = readme_content.lower()
        assert "## usage" in lower, (
            "README.md must contain a Usage section"
        )

    def test_usage_has_train_examples(self, readme_content: str):
        """Usage section must include train.py examples (Requirement 6.4)."""
        assert "train.py" in readme_content, (
            "README.md usage section must include train.py examples"
        )

    def test_usage_has_streamlit_command(self, readme_content: str):
        """Usage section must include streamlit run command (Requirement 6.4)."""
        assert "streamlit run" in readme_content, (
            "README.md usage section must include streamlit run command"
        )

    def test_contains_project_structure_section(self, readme_content: str):
        """Must contain a Project Structure section (Requirement 6.5)."""
        lower = readme_content.lower()
        assert "project structure" in lower, (
            "README.md must contain a Project Structure section"
        )

    def test_contains_colab_section(self, readme_content: str):
        """Must contain a Google Colab section (Requirement 6.6)."""
        lower = readme_content.lower()
        assert "colab" in lower, (
            "README.md must contain a Google Colab or Colab section"
        )

    def test_contains_license_section(self, readme_content: str):
        """Must contain a License section (Requirement 6.1)."""
        # Look for a heading with "License"
        assert re.search(r"^##\s+License", readme_content, re.MULTILINE), (
            "README.md must contain a License section heading"
        )
