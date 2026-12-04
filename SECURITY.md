# Security Policy

## What constitutes a security vulnerability

This is an incomplete list, but is intended to illustrate the principles.

The following are *not* considered security bugs, and any users of this package should ensure they
can recover from such states:

* the parsing functions producing an unhandled Python exception.  This is a regular, safe
  control-flow mechanism in Python.

* the parsing functions constructing a complex or memory-intensive circuit, including if it causes
  a `MemoryError` or a `RecursionError`.

* the parser taking an excessive amount of time; we make no guarantees on runtime.

* the parser reading arbitrary files named in `include` statements (or similar) while parsing the
  source.  It is users' responsibility to lock down filesystem access if they require it.

* error messages that contain information from any read file, including any named by an `include`
  statement.  Error messages naturally may contain information about what was parsed.


The following examples *would* be considered security bugs:

* the parser directly executing arbitrary Python code that is supplied within the input source file.

* the process reading or writing memory out of bounds (this is atypical for Python code, as the
  interpreter inserts bounds checks).

* the process overflowing its stack and being killed without raising a Python-space
  `RecursionError`.

## Reporting a vulnerability

Please report security vulnerability using [GitHub's private-disclosure
process](https://github.com/Qiskit/qiskit-qasm3-import/security/advisories/new).  Please do **not**
open a public issue about a potential security vulnerability.

Please make sure text is concise and written simply.  A maintainer can ask for more detail if
required.

If using LLM assistance, a human must verify that the reported bug is both correct, and reaches the
level of a "security concern" described above.  It is not helpful to allow LLMs to open
low-priority, overly verbose, or hyperbolic reports.
