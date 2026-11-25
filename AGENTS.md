# Continuing Tensil work

- When David asks to keep working, the stopping point is the requested outcome. A passing test, a packaged build, or a rejected kernel is a progress update. If the outcome is still open, report what the result changes and start the next in-scope step in the same turn.
- Answer status questions without dropping the active task. If a hardware run is outstanding, arrange for its result to return to the owning thread and act on it without waiting for another message from David.
- Hand back the work when the outcome is verified, David asks to stop, or the remaining work needs a specific decision, permission, or resource you cannot obtain. Name that blocker and what would unblock it. Continuing work does not authorize publishing or changing shared infrastructure.
- Review public tensor operations at the call site. If changing the model, backend or number of results would require another method for the same computation, fix the abstraction before adding that method.
