# MoM source style

These rules apply to MoM-owned JavaScript, C++, SYCL, shell, and PowerShell. Keep `xmrig/**`
unchanged except for a narrowly required integration fix.

- Match the surrounding language, use two-space indentation and no tabs, and put opening braces on
  the same line. Keep every line within 120 columns, and never exceed that to save a line.
- Prefer short functions, early returns, and direct ownership of state. Do not hide simple control
  flow behind wrappers or introduce an abstraction without more than one concrete use.
- Name MoM-owned files and directories in kebab-case (`worker-protocol.js`, `native-ci-job.js`); the
  exceptions are conventional or vendor-named files (`LICENSE`, `Hermes.cmake`, vendored headers)
  and `xmrig/`. JavaScript and C++ internal identifiers are camelCase; preserve snake_case names that
  are part of native, configuration, environment, pool, or wire contracts.
- Use the algorithm's name consistently in source and test paths, with kebab-case where the
  public ID contains punctuation (`equihash192_7` becomes `equihash192-7` in paths).
- Reuse the shared helpers instead of re-declaring them: `helper/validate.js` for input checks and
  `tests/common/cpp-source.js` for reading SYCL sources in tests.
- JavaScript uses strict CommonJS, `node:` for built-ins, double quotes, semicolons, `const`/`let`,
  and one space inside single-line braces and brackets (`{ return x; }`, `{ a: 1 }`, `[ 1, 2 ]`, `const { a } = b`),
  but none between adjacent ones (`[[ "a", [ 1 ]]]`, `[{ a: 1 }]`, `{ a: { b: 1 }}`).
- Keep external values unknown or optional only at genuine input or lookup boundaries; normalize or
  validate once, then keep downstream state and contracts definite. Do not add fake defaults or
  scattered fallback operators just to reduce literal `undefined` occurrences.
- C++ uses fixed-width integer types at binary boundaries, RAII for owned resources, and explicit
  validation before data enters a kernel or worker.
- Comments explain protocol rules, performance constraints, hardware/runtime limits, or surprising
  choices. Do not narrate obvious code or retain stale experiments.
- Each nontrivial function needs a concise purpose comment and any important preconditions,
  ownership, synchronization, or numerical caveats not evident from its signature.
- Tests are not type-checked: no JSDoc types or casts in them, except in the vector tables.
- Keep each SYCL algorithm's public entrypoints in its named `.cpp`. Separate device images, such as
  PearlHash's `esimd.cpp` and `v4-search.cpp`, need their own translation units. Use private `.inc` fragments
  only for substantial, named responsibilities (`state`, `device`, `search`, proof helpers), with
  namespace/include order visible in the `.cpp`; avoid entry-only indirection and trivial wrappers.
  Standalone test programs belong in `tests/`, not beside production algorithm sources.
- Keep tests behavior-focused and deterministic. A bug fix includes the smallest regression test
  that fails without it; avoid tests that pin source spelling or formatting.
- Group tests by topic, aiming for 10–20 cases per leaf suite; split large fault matrices by
  algorithm, variant, or operation. Capture and assert expected fixture output.
- Undo a test's setup (a temporary directory, a replaced global, stub or environment variable) with
  `t.after(...)` right after making it, rather than wrapping the rest of the test in `try`/`finally`.

## Line economy

Use the line width before adding lines, without trading away blank lines, comments, or clarity.

- Fill lines up to 120 columns instead of wrapping early: join wrapped argument lists, conditions,
  initializers, and string concatenations that fit on one line.
- Declare and initialize together. Merge consecutive declarations of one type into one statement
  (C++ `uint32_t lo = 0, hi = 0;`, JavaScript one `const` for consecutive bindings). Keep pointer and
  reference declarators, and unrelated variables, in separate statements, and never merge `auto` or
  class-template declarations that deduce their type from the initializer (CuTe `Tensor`, `std::array`):
  every declarator of one statement must then deduce the same type.
- A single-statement guard, loop, or `case` body stays on its line when it fits: C++
  `if (!ok) return false;`, JavaScript `if (!ok) { return false; }` (ESLint requires the braces).
- One-statement functions, accessors, and lambdas may sit on one line.
- Reflow comment paragraphs to the line limit instead of an early column, keeping all of their content.
- Keep blank lines between functions and between logical sections; never delete one to save a line.
- Do not compress control flow into dense expressions (nested ternaries, comma operators, side-effecting
  `&&` chains) to save lines; separate statements are clearer.
- Generated tables, vendored code (`xmrig/**`), and test data keep their own layout.

## Formatting

- C++, SYCL, and C follow `.clang-format`: two-space indentation, four-space continuations aligned after the open
  bracket, lambda bodies indented from their enclosing statement (not from the lambda), attached braces,
  left-bound `*` and `&`, short guards, loops, case bodies, functions, lambdas, and namespaces on one line, and at
  most one blank line in a row. Run `clang-format -i` on the files you change.
- JavaScript indentation and spacing follow ESLint (`npm run lint`; `npx eslint --fix` applies them): two-space
  indentation, `1tbs` braces with single-line blocks allowed, one space inside single-line braces and brackets
  except between adjacent ones, double quotes. C++ one-line blocks, functions and lambdas get the same inner
  spaces from clang-format (`{ return x; }`); C++ braced initializers keep the call-like `T{1, 2}` form.

Run `npm run lint` after JavaScript changes and the relevant host/build tests after native changes.
