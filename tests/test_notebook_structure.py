"""Integration test for Colab notebook structure validation.

Parses the colab_quickstart.ipynb JSON and verifies:
- Valid nbformat 4 notebook structure
- Correct cell count (15 cells)
- Cell types alternate correctly per spec
- Markdown cells contain expected section headers
- Code cells reference correct imports and functions

Validates: Requirements 4.3, 4.7
"""

import json
import os

import pytest

NOTEBOOK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "notebooks",
    "colab_quickstart.ipynb",
)


@pytest.fixture
def notebook():
    """Load and parse the Colab notebook as a Python dict."""
    assert os.path.isfile(NOTEBOOK_PATH), (
        f"Notebook not found at {NOTEBOOK_PATH}"
    )
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)
    return nb


class TestNotebookFormat:
    """Verify the notebook is valid nbformat 4 JSON."""

    def test_valid_json_structure(self, notebook):
        """Notebook has required top-level nbformat keys."""
        assert "nbformat" in notebook
        assert "cells" in notebook
        assert "metadata" in notebook

    def test_nbformat_version_4(self, notebook):
        """Notebook uses nbformat version 4."""
        assert notebook["nbformat"] == 4

    def test_has_kernel_metadata(self, notebook):
        """Notebook metadata specifies a Python 3 kernel."""
        kernelspec = notebook["metadata"].get("kernelspec", {})
        assert kernelspec.get("language") == "python"


class TestCellStructure:
    """Verify cell count and type ordering matches spec."""

    EXPECTED_CELL_TYPES = [
        "markdown",  # Cell 1: Title/badges/intro
        "code",      # Cell 2: git clone + pip install
        "code",      # Cell 3: GPU verification
        "markdown",  # Cell 4: Data Generation header
        "code",      # Cell 5: KB model demo
        "markdown",  # Cell 6: Forward Model Training header
        "code",      # Cell 7: Forward PINN training
        "markdown",  # Cell 8: Inverse Model Training header
        "code",      # Cell 9: Inverse PINN training
        "markdown",  # Cell 10: Plate Response Model header
        "code",      # Cell 11: Plate PINN training
        "markdown",  # Cell 12: Visualization header
        "code",      # Cell 13: Overpressure plot
        "code",      # Cell 14: Comparison plot
        "code",      # Cell 15: Plate heatmap
    ]

    def test_cell_count(self, notebook):
        """Notebook has exactly 15 cells."""
        assert len(notebook["cells"]) == 15

    def test_cell_types_match_spec(self, notebook):
        """Cell types follow the expected markdown/code pattern."""
        actual_types = [cell["cell_type"] for cell in notebook["cells"]]
        assert actual_types == self.EXPECTED_CELL_TYPES, (
            f"Cell type mismatch.\n"
            f"  Expected: {self.EXPECTED_CELL_TYPES}\n"
            f"  Actual:   {actual_types}"
        )


class TestMarkdownContent:
    """Verify markdown cells contain expected section headers."""

    def _get_markdown_source(self, notebook, cell_index):
        """Get the joined source text of a markdown cell (0-indexed)."""
        cell = notebook["cells"][cell_index]
        assert cell["cell_type"] == "markdown"
        source = cell["source"]
        if isinstance(source, list):
            return "".join(source)
        return source

    def test_title_cell_has_heading(self, notebook):
        """Cell 1 contains a title heading."""
        source = self._get_markdown_source(notebook, 0)
        assert "# " in source, "Title cell should have a heading"

    def test_title_cell_has_badges(self, notebook):
        """Cell 1 contains badge images."""
        source = self._get_markdown_source(notebook, 0)
        assert "[![" in source or "![" in source, "Title cell should have badges"

    def test_data_generation_header(self, notebook):
        """Cell 4 contains 'Data Generation' section header."""
        source = self._get_markdown_source(notebook, 3)
        assert "Data Generation" in source

    def test_forward_training_header(self, notebook):
        """Cell 6 contains 'Forward Model Training' section header."""
        source = self._get_markdown_source(notebook, 5)
        assert "Forward Model Training" in source

    def test_inverse_training_header(self, notebook):
        """Cell 8 contains 'Inverse Model Training' section header."""
        source = self._get_markdown_source(notebook, 7)
        assert "Inverse Model Training" in source

    def test_plate_response_header(self, notebook):
        """Cell 10 contains 'Plate Response Model' section header."""
        source = self._get_markdown_source(notebook, 9)
        assert "Plate Response Model" in source

    def test_visualization_header(self, notebook):
        """Cell 12 contains 'Visualization' section header."""
        source = self._get_markdown_source(notebook, 11)
        assert "Visualization" in source


class TestCodeCellContent:
    """Verify code cells reference correct imports and functions."""

    def _get_code_source(self, notebook, cell_index):
        """Get the joined source text of a code cell (0-indexed)."""
        cell = notebook["cells"][cell_index]
        assert cell["cell_type"] == "code"
        source = cell["source"]
        if isinstance(source, list):
            return "".join(source)
        return source

    def test_setup_cell_has_git_clone(self, notebook):
        """Cell 2 contains git clone command."""
        source = self._get_code_source(notebook, 1)
        assert "git clone" in source

    def test_setup_cell_has_pip_install(self, notebook):
        """Cell 2 contains pip install command."""
        source = self._get_code_source(notebook, 1)
        assert "pip install" in source

    def test_gpu_verification_cell(self, notebook):
        """Cell 3 references torch.cuda.is_available for GPU detection."""
        source = self._get_code_source(notebook, 2)
        assert "torch.cuda.is_available()" in source

    def test_gpu_cell_has_warning_fallback(self, notebook):
        """Cell 3 has a fallback warning for no GPU."""
        source = self._get_code_source(notebook, 2)
        # Should have an else branch with a warning message
        assert "cpu" in source.lower() or "CPU" in source

    def test_data_gen_cell_imports(self, notebook):
        """Cell 5 references KingeryBulmashModel or DataGenerator."""
        source = self._get_code_source(notebook, 4)
        has_kb = "KingeryBulmashModel" in source
        has_dg = "DataGenerator" in source
        assert has_kb or has_dg, (
            "Data generation cell should import KingeryBulmashModel or DataGenerator"
        )

    def test_forward_training_cell(self, notebook):
        """Cell 7 references ForwardBlastPINN and suppress_deepxde."""
        source = self._get_code_source(notebook, 6)
        assert "ForwardBlastPINN" in source or "forward" in source.lower()
        assert "suppress_deepxde" in source

    def test_forward_training_cell_has_progress(self, notebook):
        """Cell 7 uses ProgressReporter."""
        source = self._get_code_source(notebook, 6)
        assert "ProgressReporter" in source

    def test_inverse_training_cell(self, notebook):
        """Cell 9 references InverseBlastPINN."""
        source = self._get_code_source(notebook, 8)
        assert "InverseBlastPINN" in source

    def test_plate_training_cell(self, notebook):
        """Cell 11 references PlatePINN."""
        source = self._get_code_source(notebook, 10)
        assert "PlatePINN" in source

    def test_visualization_cell_imports(self, notebook):
        """Cell 13 references InlineVisualizer."""
        source = self._get_code_source(notebook, 12)
        assert "InlineVisualizer" in source

    def test_comparison_plot_cell(self, notebook):
        """Cell 14 produces a comparison plot (PINN vs Friedlander)."""
        source = self._get_code_source(notebook, 13)
        has_comparison = (
            "plot_waveform_comparison" in source
            or "Friedlander" in source
            or "comparison" in source.lower()
        )
        assert has_comparison, "Comparison plot cell should reference waveform comparison"

    def test_heatmap_cell(self, notebook):
        """Cell 15 produces a plate deflection heatmap."""
        source = self._get_code_source(notebook, 14)
        has_heatmap = (
            "plot_plate_heatmap" in source
            or "heatmap" in source.lower()
            or "plate" in source.lower()
        )
        assert has_heatmap, "Heatmap cell should reference plate heatmap plotting"
