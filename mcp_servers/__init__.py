"""Six dedicated MCP servers, one per specialist agent.

Each module is a stdio-based MCP server run as a separate process. Every
tool is tagged ``read``, ``write`` or ``destructive`` in its manifest
(architecture rule 5).
"""
