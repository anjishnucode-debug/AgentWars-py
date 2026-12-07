# Vendored WARCORE source

This directory contains only the WARCORE core modules required by the
AgentWars integration. The source was copied from:

- Repository: <https://github.com/anjishnucode-debug/agentwar-Warcore->
- Upstream commit: `c2208119aacef8e20c332202b16b5d11dabf5db2`
- Attribution: WARCORE maintainers, "Composable, game-agnostic Python
  decision-agent framework for AGENTWARS."

Vendored files: `agent/decision_pipeline.py`, `agent/strategy_selector.py`,
`agent/fallback.py`, `evaluation/state_evaluator.py`, and their package
initializers. The two AgentWars-specific adapters are implemented in
`warcore_integration.py`; this copy does not depend on WARCORE's unpublished
working-tree changes.

The referenced upstream commit contains no tracked license file. This vendoring
is included with project-owner authorization; confirm licensing before
redistributing this AgentWars fork outside that authorization.
