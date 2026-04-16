"""Tests for ISE config class defaults in config/settings.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest

from vaxscope.config.settings import (
    VaxScopeConfig,
    OutcomeConfig,
    PanelDiscoveryConfig,
    ThresholdConfig,
    CoPConfig,
)


class TestOutcomeConfig:
    """Tests for OutcomeConfig defaults."""

    def test_enabled_default_true(self):
        assert OutcomeConfig().enabled is True


class TestPanelDiscoveryConfig:
    """Tests for PanelDiscoveryConfig defaults."""

    def test_method_default_stability_selection(self):
        assert PanelDiscoveryConfig().method == "stability_selection"

    def test_bootstrap_n_default(self):
        assert PanelDiscoveryConfig().bootstrap_n == 1000

    def test_max_panel_size_default(self):
        assert PanelDiscoveryConfig().max_panel_size == 10


class TestThresholdConfig:
    """Tests for ThresholdConfig defaults."""

    def test_method_default_youden(self):
        assert ThresholdConfig().method == "youden"

    def test_generate_signature_card_default_true(self):
        assert ThresholdConfig().generate_signature_card is True


class TestCoPConfig:
    """Tests for CoPConfig defaults."""

    def test_run_mediation_default_true(self):
        assert CoPConfig().run_mediation is True

    def test_mediation_bootstrap_n_default(self):
        assert CoPConfig().mediation_bootstrap_n == 1000


class TestVaxScopeConfigISEIntegration:
    """Tests for ISE sub-configs on VaxScopeConfig."""

    def test_has_all_ise_sub_configs(self):
        config = VaxScopeConfig()
        for attr in ["outcome", "panel_discovery", "threshold", "cop"]:
            assert hasattr(config, attr), f"VaxScopeConfig missing attribute: {attr}"

    def test_ise_sub_config_types(self):
        config = VaxScopeConfig()
        assert isinstance(config.outcome, OutcomeConfig)
        assert isinstance(config.panel_discovery, PanelDiscoveryConfig)
        assert isinstance(config.threshold, ThresholdConfig)
        assert isinstance(config.cop, CoPConfig)

    def test_from_dict_with_ise_keys(self):
        config = VaxScopeConfig.from_dict({
            "panel_discovery": {"max_panel_size": 7, "bootstrap_n": 500},
            "cop": {"run_mediation": False},
        })
        assert config.panel_discovery.max_panel_size == 7
        assert config.panel_discovery.bootstrap_n == 500
        assert config.cop.run_mediation is False
