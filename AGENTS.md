# Agent Directives
- Always use the `codegraph` MCP tools (`find_callers`, `get_symbol`, `get_dependencies`, `explore`) to inspect code and map architecture.
- Never read full source files into context unless you are actively preparing to edit them.
# Tool Directives
- For all codebase questions, architecture traces, and navigation, you MUST prioritize the following tools:
  - `codegraph_explore`
  - `codegraph_search`
  - `codegraph_callers`
  - `codegraph_callees`
  - `codegraph_impact`
  - `codegraph_node`
- Do NOT read full files into the context window unless you are explicitly generating a patch or editing that file.
